"""Stream reviewed Wave 4 European text into private packs. Also shared by E27.

The default output is reviewed JSONL. --tokenizer adds verified-count uint16
shards and Parquet document metadata. No downloads or model imports.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
import os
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

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import regex  # Unicode Script properties, including supplementary planes


ROOT = Path(__file__).resolve().parent
WAVE4_CONFIGS_DIR = ROOT / "configs" / "wave4_e24_e31"
MAX_LINE_BYTES = 1 << 20
TOKENIZER_SHA256 = "4fd99c5408976bba5de83b7ad31ea21c2fecdf97e0e82b9916ebf497899166ba"
SHARD_TOKENS = 64_000_000
MIN_SCRIPT_PERCENT = 80
FORBIDDEN_WEIGHT_SUFFIXES = frozenset({
    ".pt", ".pth", ".safetensors", ".gguf", ".bin", ".onnx", ".ckpt",
    ".pkl", ".pickle", ".npy", ".npz", ".dll", ".so", ".exe",
})
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
SOURCES = {
    "common_voice": ("mozilla/common-voice-language-sentences", {"CC0-1.0"}),
    "tatoeba": ("tatoeba/text-sentence-export", {"CC0-1.0", "CC-BY-2.0-FR"}),
    "wikidata": ("wikidata/structured-entity-export", {"CC0-1.0"}),
}
LICENSE_PATHS = {
    "CC0-1.0": "/publicdomain/zero/1.0",
    "CC-BY-2.0-FR": "/licenses/by/2.0/fr",
}
RIGHTS_PAGES = {
    "tatoeba": "https://tatoeba.org/en/downloads",
    "common_voice": "https://common-voice.github.io/common-voice-docs/en/datasets/data-rights/",
    "wikidata": "https://www.wikidata.org/wiki/Wikidata:Copyright",
}
FIELDS = set(
    "family source_id revision doc_id group_id url raw_license license license_url "
    "notice_sha256 attribution provenance text num_tokens pii_redactions checks language".split()
)
STRING_FIELDS = FIELDS - {"num_tokens", "pii_redactions", "checks"}
CHECKS = set(
    "rights_at_revision file_or_work_license human_origin no_unlicensed_embeds "
    "pii_and_secrets topic_and_quality heldout_clean dedup_and_split "
    "language_verified translation_grouped".split()
)
HEX = re.compile("[0-9a-f]{64}")


@dataclass(frozen=True)
class Family:
    language: str
    weight_millionths: int
    scripts: tuple[str, ...] = ("Latin",)
    require_any: tuple[str, ...] = ()
    forbid: tuple[str, ...] = ()


FAMILIES = {
    "e26_spanish": Family("es", 190000),
    "e26_french": Family("fr", 170000),
    "e26_german": Family("de", 170000),
    "e26_italian": Family("it", 160000),
    "e26_portuguese": Family("pt", 160000),
    "e26_polish": Family("pl", 150000),
}


class PackError(ValueError):
    """Only fixed, content-free reason codes may be reported."""


def default_builder_recipe_path(expert: str) -> Path:
    return WAVE4_CONFIGS_DIR / "builders" / f"{expert.lower()}_builder.json"


def require(ok, reason):
    if not ok:
        raise PackError(reason)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, "duplicate_json_key")
        obj[key] = value
    return obj


def bad_number(_):
    # Neither the pins nor the record schema has floating-point fields.
    raise PackError("invalid_number")


def parse(raw):
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique_object,
            parse_constant=bad_number,
            parse_float=bad_number,
        )
    except PackError:
        raise
    except (ValueError, RecursionError, OverflowError):
        raise PackError("invalid_json") from None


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
    require(
        bool(raw)
        and not raw.replace("/", "\\").startswith("\\\\")
        and not (path.drive and not path.root)
        and ":" not in raw.replace("\\", "/")[len(path.drive):]
        and ".." not in path.parts
        and ".." not in raw.replace("\\", "/").split("/")
        and not _has_forbidden_weight_suffix(path),
        reason,
    )
    abs_path = path.absolute()
    require(
        not _has_forbidden_weight_suffix(abs_path)
        and not any(_is_link_or_reparse(cur) for cur in (abs_path, *abs_path.parents)),
        reason,
    )
    return abs_path


def input_file(path, suffixes):
    path = Path(path)
    require(path.name.lower().endswith(suffixes), "invalid_input_file")
    abs_path = _preflight_path_chain(path, reason="invalid_input_file")
    require(abs_path.is_file(), "invalid_input_file")
    actual = abs_path.resolve(strict=True)
    require(
        actual.name.lower().endswith(suffixes) and not _has_forbidden_weight_suffix(actual),
        "invalid_input_file",
    )
    return actual


def verify_builder_recipe(path, expert: str, families: dict[str, Family]) -> None:
    with input_file(path, ".json").open("rb") as stream:
        raw = stream.read(2 * 1024 * 1024 + 1)
    require(len(raw) <= 2 * 1024 * 1024, "oversize_recipe")

    def finite_float(token: str) -> float:
        val = float(token)
        require(math.isfinite(val), "invalid_recipe")
        return val

    try:
        recipe = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique_object,
            parse_constant=bad_number,
            parse_float=finite_float,
        )
    except (PackError, ValueError, RecursionError):
        raise PackError("invalid_recipe") from None
    require(
        isinstance(recipe, dict)
        and recipe.get("schema") == "orrery-wave4-corpus-recipe-v1"
        and recipe.get("expert") == expert
        and isinstance(recipe.get("sources"), dict)
        and set(recipe["sources"]) == set(SOURCES)
        and isinstance(recipe.get("families"), list),
        "invalid_recipe",
    )
    observed = {
        item.get("name"): (item.get("language"), item.get("weight_millionths"))
        for item in recipe["families"]
        if isinstance(item, dict)
    }
    expected = {name: (spec.language, spec.weight_millionths) for name, spec in families.items()}
    require(observed == expected, "invalid_recipe")


def read_pins(path):
    with input_file(path, ".json").open("rb") as stream:
        raw = stream.read(65537)
    require(len(raw) <= 65536, "oversize_pins")
    pins = parse(raw)
    require(isinstance(pins, dict) and pins and pins.keys() <= SOURCES.keys(), "invalid_sources")
    for spec in pins.values():
        require(
            isinstance(spec, dict)
            and spec.keys() == {"revision", "rights_evidence_sha256"}
            and all(isinstance(v, str) and HEX.fullmatch(v) for v in spec.values()),
            "invalid_pin",
        )
    return pins


def lines(stream):
    """Bound memory even for a single unbroken line in a compressed export."""
    while raw := stream.readline(MAX_LINE_BYTES + 1):
        if len(raw) > MAX_LINE_BYTES:
            while raw and not raw.endswith(b"\n"):
                raw = stream.readline(MAX_LINE_BYTES + 1)
            yield None
        else:
            yield raw


SCRIPT_NAMES = (
    "Latin", "Han", "Hiragana", "Katakana", "Hangul", "Arabic",
    "Devanagari", "Cyrillic", "Greek",
)
# Restrict both numerator and denominator to letters. Combining vowel signs,
# variation selectors, numbers, spaces, punctuation and emoji are neutral.
LETTER = regex.compile(
    "|".join(rf"(?P<{name}>[\p{{L}}&&\p{{sc={name}}}])" for name in SCRIPT_NAMES)
    + r"|(?P<Other>[\p{L}--[\p{sc=Common}\p{sc=Inherited}]])",
    regex.V1,
)


def script_counts(text):
    return Counter(match.lastgroup for match in LETTER.finditer(unicodedata.normalize("NFC", text)))


def check_scripts(spec, counts):
    total = counts.total()
    require(total, "no_script_letters")
    matching = sum(counts[name] for name in spec.scripts)
    require(100 * matching >= MIN_SCRIPT_PERCENT * total, "script_fraction")
    require(
        not spec.require_any or any(counts[name] for name in spec.require_any),
        "missing_required_script",
    )
    require(not any(counts[name] for name in spec.forbid), "unexpected_script")


CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\u202a-\u202e\u2066-\u2069\ufffd]")
PRIVATE = re.compile(
    r"[\w.+-]{1,64}@[\w.-]{1,253}\.[a-z]{2,}|-----BEGIN [A-Z0-9 ]{0,48}PRIVATE KEY(?: BLOCK)?-----|"
    r"(?:hf_|gh[pousr]_|github_pat_|sk-|glpat-|xox[baprs]-|AIza)[\w-]{8,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"\bbearer\s+\S+|"
    r"(?:^|[^a-z0-9_])[\"']?(?:[a-z0-9_]{1,64}[_-])?"
    r"(?:aws_secret_access_key|db_password|password|passwd|api[_-]?key|client[_-]?secret|"
    r"secret(?:[_-]?key)?|(?:access|auth|refresh|session)[_-]?token|hf[_-]?token|authorization)"
    r"[\"']?\s*[:=]|"
    r"(?<![A-Za-z0-9])[A-Za-z]:[/\\]|\\\\|file:/|"
    r"(?:(?<![A-Za-z0-9_./-])|(?<=/mnt/[A-Za-z])|(?<=/var))/(?:home|Users|users|private|tmp|mnt|root|etc)(?:/|$)|"
    r"https?://[^/\s]{1,255}@|"
    r"\b(?:127\.\d+|10\.\d+|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b|\blocalhost\b|\[::1\]",
    re.I,
)
RESTRICTED = re.compile(
    r"\b(?:CC[- ]BY[- ](?:NC|ND|SA)|[AL]?GPL(?:v?\d+)?|MPL|GNU (?:Affero |Lesser )?General Public License|"
    r"all rights reserved|share[- ]?alike|non[- ]?commercial|no[- ]?derivatives|"
    r"no[- ]?AI|do not train|training (?:prohibited|forbidden|not permitted)|"
    r"(?:no|not for|do not use for|prohibits?)[- ](?:commercial use|(?:AI |model |machine learning )?training))\b",
    re.I | re.ASCII,
)
WIKIDATA = re.compile(r"/(?:wiki/(?:Q\d+|Property:P\d+|Lexeme:L\d+|EntitySchema:E\d+)|entity/[QPL]\d+)/?")


def evidence_url(value):
    try:
        url = urlsplit(value)
        valid = (
            url.scheme == "https"
            and url.hostname
            and "." in url.hostname
            and url.netloc.lower() == url.hostname
            and not url.query
            and not url.fragment
            and not re.search(r"[\s\\?#]", value)
            and "%" not in url.netloc
        )
    except ValueError:
        valid = False
    require(valid, "invalid_evidence_url")
    return url


def validate_record(row, families, pins):
    """Validate Wave 4 attestations. The caller must independently substantiate them."""
    require(isinstance(row, dict) and row.keys() == FIELDS, "invalid_fields")
    for field in STRING_FIELDS:
        value = row[field]
        require(
            isinstance(value, str)
            and value.strip()
            and not CONTROL.search(value)
            and len(value) <= (65536 if field == "text" else 4096),
            "invalid_string",
        )
    for key in ("doc_id", "group_id"):
        require(row[key] == row[key].strip() and not re.search(r"[\r\n\t]", row[key]), "invalid_id")
    spec = families.get(row["family"])
    require(spec and row["language"] == spec.language, "wrong_family_or_language")
    source = row["source_id"]
    require(source in pins and row["revision"] == pins[source]["revision"], "unpinned_source")
    require(row["provenance"] == "human", "nonhuman_provenance")
    license_id = row["license"]
    require(license_id == row["raw_license"] and license_id in SOURCES[source][1], "license_not_permitted")
    require(HEX.fullmatch(row["notice_sha256"]), "invalid_notice_digest")
    doc = evidence_url(row["url"])
    # Reviewed mirrors can have other hosts. A known source URL cannot be
    # relabelled as a different source to gain that source's license options.
    for host, owner in (
        ("wikidata.org", "wikidata"),
        ("tatoeba.org", "tatoeba"),
        ("commonvoice.mozilla.org", "common_voice"),
        ("common-voice.github.io", "common_voice"),
    ):
        if doc.hostname == host or doc.hostname.endswith("." + host):
            require(source == owner, "source_url_mismatch")
    if source == "wikidata":
        require(
            doc.hostname in {"www.wikidata.org", "wikidata.org"} and WIKIDATA.fullmatch(doc.path),
            "wikidata_namespace",
        )
    rights = evidence_url(row["license_url"])
    require(
        row["license_url"] == RIGHTS_PAGES[source]
        or (rights.hostname == "creativecommons.org" and rights.path.rstrip("/") == LICENSE_PATHS[license_id])
        or (rights.hostname == "spdx.org" and rights.path == f"/licenses/{license_id}.html"),
        "license_url_mismatch",
    )
    flags = row["checks"]
    require(
        isinstance(flags, dict) and flags.keys() == CHECKS and all(flag is True for flag in flags.values()),
        "failed_review",
    )
    require(type(row["pii_redactions"]) is int and 0 <= row["pii_redactions"] < 2**63, "invalid_pii_count")
    require(type(row["num_tokens"]) is int and 4 <= row["num_tokens"] <= 2048, "token_window")
    for key in ("text", "url", "doc_id", "group_id", "attribution"):
        value = unicodedata.normalize("NFKC", unquote(unquote(row[key])))
        require(not CONTROL.search(value) and not PRIVATE.search(value), "private_identifier")
        require(not RESTRICTED.search(" ".join(value.split())), "restricted_terms")
        for header in re.findall(r"SPDX-License-Identifier:\s*([^\r\n]*)", value, re.I):
            require(header.strip() == license_id, "conflicting_spdx")
    return spec


def identities(row):
    group = sha(row["group_id"])
    item = sha(row["source_id"] + "\0" + row["doc_id"])
    split = "validation" if int(group[:16], 16) % 100 == 0 else "train"
    return split, group, item


def dedup_index(work):
    # A single insert checks both unique keys without poisoning either on rejection.
    db = sqlite3.connect(work / "seen.db" if work else ":memory:")
    try:
        db.execute("PRAGMA mmap_size=0")
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA cache_size=-8192")
        if work is None:
            db.execute("PRAGMA page_size=4096")
            db.execute("PRAGMA max_page_count=65536")  # 256 MiB dry-run ceiling
        db.execute("CREATE TABLE seen (id BLOB PRIMARY KEY, body BLOB UNIQUE) WITHOUT ROWID")
        return db
    except BaseException:
        db.close()
        raise


def admit_once(db, item, text):
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    result = db.execute(
        "INSERT OR IGNORE INTO seen VALUES (?, ?)",
        (bytes.fromhex(item), bytes.fromhex(sha(normalized))),
    )
    require(result.rowcount == 1, "duplicate_document")


def load_tokenizer(path):
    """Use the exact recipe tokenizer bytes. Never load a checkpoint or execute remote code."""
    from tokenizers import Tokenizer

    raw_path = Path(path)
    abs_path = _preflight_path_chain(raw_path, reason="invalid_input_file")
    target = abs_path / "tokenizer.json" if abs_path.is_dir() else abs_path
    checked = input_file(target, ".json")
    with checked.open("rb") as stream:
        data = stream.read(4 * 1024 * 1024)
    require(hashlib.sha256(data).hexdigest() == TOKENIZER_SHA256, "wrong_tokenizer")
    tokenizer = Tokenizer.from_str(data.decode("utf-8"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    tokenizer.encode_special_tokens = True  # treat embedded special-token spellings as literal prose
    require(
        tokenizer.token_to_id("<|file_sep|>") == 15
        and tokenizer.token_to_id("<eos>") == 2
        and tokenizer.get_vocab_size() == 32768,
        "wrong_framing",
    )
    return tokenizer


def frame(tokenizer, row):
    ids = tokenizer.encode(row["text"], add_special_tokens=False).ids
    require(len(ids) + 2 == row["num_tokens"], "token_count_mismatch")
    require(all(40 <= token < 32768 for token in ids), "invalid_body_id")
    return struct.pack(f"<{len(ids) + 2}H", 15, *ids, 2)


class TokenStream:
    """One split of one family. Rotate train shards only between documents."""

    def __init__(self, directory, split, target, stack):
        import pyarrow as pa
        import pyarrow.parquet as pq

        self.pa, self.pq = pa, pq
        self.schema = pa.schema([
            ("split", pa.string()), ("doc_index", pa.int64()), ("token_offset", pa.int64()),
            ("token_length", pa.int64()), ("source", pa.string()), ("id", pa.string()),
            ("url", pa.string()), ("licence", pa.string()), ("family", pa.string()),
            ("text_sha256", pa.string()), ("shard", pa.string()), ("path", pa.string()),
            ("pii_redactions", pa.int64()),
        ])
        self.directory, self.split, self.target = directory, split, target
        self.records = []
        self.pending = []
        self.index = 0
        self.handles = ExitStack()
        stack.callback(self.handles.close)
        self.tokens = 0

    def start(self):
        name = "val" if self.split == "val" else f"train_{len(self.records):03d}"
        self.path = self.directory / (name + ".bin")
        self.meta = self.directory / (name + ".doc_meta.parquet")
        self.binary = self.handles.enter_context(self.path.open("xb"))
        self.parquet = self.handles.enter_context(self.pq.ParquetWriter(self.meta, self.schema))
        self.digest = hashlib.sha256()
        self.docs = 0

    def flush(self):
        if self.pending:
            self.parquet.write_table(self.pa.Table.from_pylist(self.pending, schema=self.schema))
            self.pending.clear()

    def add(self, row, data, document_id):
        length = len(data) // 2
        if self.split == "train" and self.tokens and self.tokens + length > self.target:
            self.finish()
        if not self.tokens:
            self.start()
        self.binary.write(data)
        self.digest.update(data)
        self.pending.append({
            "split": self.split, "doc_index": self.index, "token_offset": self.tokens,
            "token_length": length, "source": row["source_id"], "id": document_id,
            "url": row["url"], "licence": row["license"], "family": "open_licensed",
            "text_sha256": sha(row["text"]), "shard": self.path.name, "path": None,
            "pii_redactions": row["pii_redactions"],
        })
        if len(self.pending) >= 512:
            self.flush()
        self.tokens += length
        self.docs += 1
        self.index += 1

    def finish(self):
        self.flush()
        self.handles.close()
        require(
            self.path.stat().st_size == 2 * self.tokens and file_digest(self.path) == self.digest.hexdigest(),
            "shard_verification_failed",
        )
        require(self.pq.read_metadata(self.meta).num_rows == self.docs, "metadata_verification_failed")
        self.records.append({
            "filename": self.path.name, "num_tokens": self.tokens, "num_bytes": 2 * self.tokens,
            "raw_docs": self.docs, "nonempty_docs": self.docs, "sha256": self.digest.hexdigest(),
            "doc_meta": {"filename": self.meta.name, "sha256": file_digest(self.meta), "rows": self.docs},
        })
        self.tokens = 0


def shard_manifest(name, train, val, sources):
    n_val, n_train = val.index, train.index
    pos = n_val
    for info in train.records:
        info["doc_range"] = [pos, pos + info["raw_docs"]]
        pos += info["raw_docs"]
    train_tokens = sum(info["num_tokens"] for info in train.records)
    val_tokens = val.records[0]["num_tokens"]
    return {
        "format_version": 2, "schema": "orrery-wave4-multilingual-shards-v1",
        "dataset": name, "family": "open_licensed", "dtype": "uint16",
        "document_format": "<|file_sep|>{text}<eos>", "file_sep_encoding": "special-token-id",
        "file_sep_token_id": 15, "eos_token_id": 2, "pad_token_id": 0, "bos_token_id": 1,
        "unk_token_id": 3, "vocab_size": 32768, "tokenizer_json_sha256": TOKENIZER_SHA256,
        "sources": sources, "doc_meta": {"schema": "orrery-v5-doc-meta-v2", "columns": train.schema.names},
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, n_val], "train": [n_val, pos]},
        "doc_counts": {
            "val_nonempty_docs": n_val, "train_nonempty_docs": n_train, "total": pos,
            "tokenizer_skip": 0, "val_raw_docs": n_val, "train_raw_docs": n_train,
        },
        "token_counts": {"val": val_tokens, "train": train_tokens, "total": val_tokens + train_tokens},
        "total_documents": pos, "total_tokens": val_tokens + train_tokens, "complete": True,
        "shards": {"val": val.records[0], "train_shards": train.records},
    }


def empty_stats(spec):
    return {
        "language": spec.language, "weight_millionths": spec.weight_millionths,
        "target_scripts": spec.scripts, "require_any": spec.require_any, "forbid": spec.forbid,
        "accepted": 0, "train": 0, "validation": 0, "tokens": 0,
        "script_counts": Counter(), "observed_script_counts": Counter(),
        "license_counts": Counter(), "source_counts": Counter(),
    }


def pack(args, expert, families, inputs, pins, tokenizer, work):
    stage = work / "packs" if work else None
    if stage:
        stage.mkdir()
    stats = {name: empty_stats(spec) for name, spec in families.items()}
    reasons = Counter()
    seen = 0
    json_outputs = {}
    token_outputs = {}
    with ExitStack() as stack:
        db = stack.enter_context(closing(dedup_index(work)))
        for path in inputs:
            opener = gzip.open if path.suffix.lower() == ".gz" else open
            with opener(path, "rb") as stream:
                for raw in lines(stream):
                    seen += 1
                    try:
                        require(raw is not None, "record_too_large")
                        row = parse(raw)
                        spec = validate_record(row, families, pins)
                        name = row["family"]
                        current = stats[name]
                        counts = script_counts(row["text"])
                        current["observed_script_counts"].update(counts)
                        check_scripts(spec, counts)
                        data = frame(tokenizer, row) if tokenizer is not None else None
                        split, group, item = identities(row)
                        admit_once(db, item, row["text"])
                    except PackError as exc:
                        reasons[str(exc)] += 1
                        continue

                    current["accepted"] += 1
                    current[split] += 1
                    current["tokens"] += row["num_tokens"]
                    current["script_counts"].update(counts)
                    current["license_counts"][row["license"]] += 1
                    current["source_counts"][row["source_id"]] += 1
                    if stage is None:
                        continue
                    key = name, split
                    if key not in json_outputs:
                        directory = stage / name
                        directory.mkdir(exist_ok=True)
                        output = stack.enter_context((directory / f"{split}.jsonl").open("xb"))
                        json_outputs[key] = (output, hashlib.sha256())
                        if data is not None:
                            short = "val" if split == "validation" else "train"
                            token_outputs[key] = TokenStream(directory, short, args.shard_tokens, stack)
                    output, digest = json_outputs[key]
                    rendered = json_bytes(row)
                    output.write(rendered)
                    digest.update(rendered)
                    if data is not None:
                        token_outputs[key].add(row, data, f"{group}:{item}")
        for writer in token_outputs.values():
            writer.finish()

    missing = []
    for name, current in stats.items():
        counts = current["script_counts"]
        matched = sum(counts[s] for s in families[name].scripts)
        current["target_letter_fraction"] = round(matched / counts.total(), 6) if counts else None
        if current["accepted"] and not (current["train"] and current["validation"]):
            missing.append(name)
    accepted = seen - reasons.total()
    blockers = []
    if reasons and args.fail_on_reject:
        blockers.append("rows_rejected")
    if not accepted:
        blockers.append("no_accepted_records")
    if tokenizer is not None and missing:
        blockers.append("missing_train_or_validation")
    summary = {
        "expert": expert, "seen": seen, "accepted": accepted,
        "rejected": reasons.total(), "rejection_reasons": reasons, "families": stats,
        "min_script_percent": MIN_SCRIPT_PERCENT, "tokenized": tokenizer is not None,
        "incomplete_splits": missing, "publish_blockers": blockers, "dry_run": args.dry_run,
    }
    print(json.dumps(summary, sort_keys=True))
    if blockers and (not args.dry_run or args.fail_on_reject and reasons):
        raise PackError(blockers[0])
    if stage is None:
        return

    files = []
    for (name, split), (output, digest) in sorted(json_outputs.items()):
        path = Path(output.name)
        require(file_digest(path) == digest.hexdigest(), "jsonl_verification_failed")
        files.append({
            "path": path.relative_to(stage).as_posix(),
            "sha256": digest.hexdigest(),
            "bytes": path.stat().st_size,
            "records": stats[name][split],
        })
    if token_outputs:
        for name, current in stats.items():
            if not current["accepted"]:
                continue
            sources = [
                {
                    "name": key, "dataset_id": SOURCES[key][0], "provenance": "human",
                    "family": "open_licensed", **pins[key],
                }
                for key in sorted(current["source_counts"])
            ]
            manifest = shard_manifest(
                name,
                token_outputs[name, "train"],
                token_outputs[name, "validation"],
                sources,
            )
            path = stage / name / "manifest.json"
            path.write_bytes(json_bytes(manifest))
            files.append({"path": f"{name}/manifest.json", "sha256": file_digest(path)})
    manifest = {
        **summary,
        "schema": "orrery-reviewed-jsonl-pack-v1",
        "files": files,
        "pins": pins,
        "split_rule": "sha256(group_id UTF-8)[:8] big-endian modulo 100 == 0 for validation",
        "tokenizer_json_sha256": TOKENIZER_SHA256 if token_outputs else None,
        "shard_target_tokens": args.shard_tokens if token_outputs else None,
        "limitations": [
            "Private candidate data. Review flags, rights evidence and notices require independent verification.",
            "Near-duplicate grouping and heldout decontamination must be independently established upstream.",
            "Token counts are supplied by the reviewer unless tokenized is true.",
        ],
    }
    (stage / "manifest.json").write_bytes(json_bytes(manifest))


def output_directory(value):
    require(value, "output_dir_required")
    path = Path(value)
    abs_path = _preflight_path_chain(path, reason="unsafe_output_path")
    require(not os.path.lexists(abs_path), "output_exists")
    result = abs_path.resolve()
    require(
        result != ROOT
        and not _has_forbidden_weight_suffix(result)
        and not os.path.lexists(result),
        "unsafe_output_path",
    )
    return result


@contextmanager
def staging(parent):
    # On Windows a 0700 temporary directory can exclude the restricted
    # process that created it. Inherit the workspace ACL there.
    work = parent / (".pack-" + uuid4().hex)
    work.mkdir(mode=0o777 if os.name == "nt" else 0o700)
    try:
        yield work
    finally:
        if work.exists() and work.resolve().parent == parent.resolve() and not _is_link_or_reparse(work):
            shutil.rmtree(work)


def run(expert, families, argv=None):
    default_rec = default_builder_recipe_path(expert)
    parser = argparse.ArgumentParser(description=f"Pack reviewed Wave 4 {expert} text (CPU only).")
    parser.add_argument("--input", action="append", required=True, help="Reviewed .jsonl or .jsonl.gz, repeatable")
    parser.add_argument("--pins", required=True, help="Reviewed source revision and rights hashes (.json)")
    parser.add_argument(
        "--recipe", type=Path, default=default_rec if default_rec.is_file() else None,
        help="Wave-4 builder recipe JSON under tools/corpus/configs/wave4_e24_e31/builders/",
    )
    parser.add_argument("--output-dir", help="New output directory")
    parser.add_argument("--dry-run", action="store_true", help="Validate and report counts without writing files")
    parser.add_argument("--fail-on-reject", action="store_true", help="Exit 2 and publish nothing on any rejection")
    parser.add_argument("--tokenizer", help="Also pack uint16 shards using tok32k_ml_v2 directory or tokenizer.json")
    parser.add_argument("--shard-tokens", type=int, default=SHARD_TOKENS, help="Train shard target, whole documents")
    args = parser.parse_args(argv)
    try:
        require(args.shard_tokens > 0, "invalid_shard_target")
        if args.recipe is not None:
            verify_builder_recipe(args.recipe, expert, families)
        inputs = [input_file(path, (".jsonl", ".jsonl.gz")) for path in args.input]
        require(len(inputs) == len(set(inputs)), "duplicate_input")
        pins = read_pins(args.pins)
        tokenizer = load_tokenizer(args.tokenizer) if args.tokenizer else None
        if args.dry_run:
            if args.output_dir:
                _preflight_path_chain(Path(args.output_dir), reason="unsafe_output_path")
            pack(args, expert, families, inputs, pins, tokenizer, None)
        else:
            target = output_directory(args.output_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            for cur in (target.parent, *target.parent.parents):
                require(not _is_link_or_reparse(cur), "unsafe_output_path")
            with staging(target.parent) as work:
                pack(args, expert, families, inputs, pins, tokenizer, work)
                require(not os.path.lexists(target), "output_exists")
                (work / "packs").rename(target)
        return 0
    except PackError as exc:
        reason = str(exc)
    except sqlite3.Error as exc:
        reason = (
            "dry_run_index_full"
            if args.dry_run and getattr(exc, "sqlite_errorcode", 0) == sqlite3.SQLITE_FULL
            else "dedup_index_error"
        )
    except ImportError:
        reason = "tokenized_output_requires_tokenizers_and_pyarrow"
    except (OSError, EOFError, zlib.error, RuntimeError, ValueError):
        reason = "read_or_write_failure"
    print(f"packer_error: {reason}", file=sys.stderr)
    return 2


def main(argv=None):
    return run("E26", FAMILIES, argv)


if __name__ == "__main__":
    raise SystemExit(main())
