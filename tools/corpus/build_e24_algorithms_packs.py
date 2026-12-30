"""Offline Wave 4 E24 packer and common streaming machinery for E24/E25.

Input is reviewed human-document JSONL, never executable source or a model.
Run with --help for the record schema, optional token shards and trust limits.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, dataclass
import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import struct
import sys
import unicodedata
from urllib.parse import quote, unquote
from uuid import uuid4
import zlib

LANE = Path(__file__).resolve().parent
WAVE4_CONFIGS_DIR = LANE / "configs" / "wave4_e24_e31"
MAX_LINE = 2 * 1024 * 1024
TOKENIZER_SHA256 = "4fd99c5408976bba5de83b7ad31ea21c2fecdf97e0e82b9916ebf497899166ba"
SHARD_TOKENS = 64_000_000
FIELDS = frozenset(
    "family source_id revision doc_id group_id url raw_license license "
    "license_url notice_sha256 attribution provenance text num_tokens "
    "pii_redactions checks path".split()
)
CHECKS = frozenset(
    "rights_at_revision file_or_work_license human_origin no_unlicensed_embeds "
    "pii_and_secrets topic_and_quality heldout_clean dedup_and_split "
    "headers_and_repository_agree".split()
)
PERMISSIVE = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "CC0-1.0"}
FORBIDDEN_WEIGHT_SUFFIXES = frozenset({
    ".pt", ".pth", ".safetensors", ".gguf", ".bin", ".onnx", ".ckpt",
    ".pkl", ".pickle", ".npy", ".npz", ".dll", ".so", ".exe",
})
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    license: str
    license_file: str
    path_pattern: str
    notice_sha256: str = ""
    terms: tuple[str, ...] = ()

    def url(self, path: str) -> str:
        return f"https://github.com/{self.repo}/blob/{self.revision}/{quote(path)}"


@dataclass(frozen=True)
class Family:
    weight_millionths: int
    sources: tuple[str, ...]
    terms: tuple[str, ...]
    tag: str


SOURCES = {
    "algorithms_python": Source(
        "TheAlgorithms/Python", "9059f70e80e3be3c987b9e7c20d63f5053b0d440",
        "MIT", "LICENSE.md", r"(?!.*\b(?:tests|data)/).+\.(?:py|md)",
    ),
    "algorithms_cpp": Source(
        "TheAlgorithms/C-Plus-Plus", "d60c9974d30efb0cfad0175487227e03be8c403e",
        "MIT", "LICENSE", r"(?!.*\b(?:tests|data)/).+\.(?:cpp|hpp|h|md)",
    ),
    "ac_library": Source(
        "atcoder/ac-library", "864245a00b00dd008d1abfdc239618fdb7d139da",
        "CC0-1.0", "LICENSE", r"(?:atcoder/|document_(?:ja|en)/(?!lib/)).+\.(?:py|cpp|hpp|h|md)",
    ),
}
FAMILIES = {
    "e24_dynamic_programming": Family(
        280000, tuple(SOURCES),
        ("dynamic programming", "dp[", "memoization", "knapsack"), "dynamic_programming",
    ),
    "e24_graph_algorithms": Family(
        280000, tuple(SOURCES),
        ("graph", "dijkstra", "shortest path", "minimum spanning"), "graphs",
    ),
    "e24_data_structures": Family(
        220000, tuple(SOURCES),
        ("segment tree", "fenwick", "disjoint set", "binary indexed"), "data_structures",
    ),
    "e24_complexity_optimization": Family(
        220000, tuple(SOURCES),
        ("complexity", "amortized", "asymptotic", "optimiz"), "complexity",
    ),
}


class Reject(ValueError):
    """Only fixed, non-sensitive reason codes may be reported."""


def default_builder_recipe_path(expert: str) -> Path:
    return WAVE4_CONFIGS_DIR / "builders" / f"{expert.lower()}_builder.json"


def require(ok, reason):
    if not ok:
        raise Reject(reason)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dump(obj) -> bytes:
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, "duplicate_key")
        obj[key] = value
    return obj


def _invalid_number(_):
    raise Reject("invalid_number")


def parse(raw: bytes) -> dict:
    try:
        row = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique,
            parse_constant=_invalid_number,
            parse_float=_invalid_number,
        )
        require(isinstance(row, dict), "not_object")
        return row
    except Reject:
        raise
    except (ValueError, RecursionError):
        raise Reject("invalid_json") from None


WEIGHT_PATH = re.compile(
    r"\.(?:pt|pth|safetensors|gguf|bin|onnx|ckpt|pkl|pickle|npy|npz|dll|so|exe)(?:[./\\:]|$)",
    re.I,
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


def _preflight_path_chain(value) -> Path:
    path = Path(value)
    raw = str(path)
    if (
        not raw
        or raw.replace("/", "\\").startswith("\\\\")
        or (path.drive and not path.root)
        or ":" in raw.replace("\\", "/")[len(path.drive):]
        or ".." in path.parts
        or ".." in raw.replace("\\", "/").split("/")
        or WEIGHT_PATH.search(raw)
        or _has_forbidden_weight_suffix(path)
    ):
        raise ValueError("invalid path")
    abs_path = path.absolute()
    if (
        WEIGHT_PATH.search(str(abs_path))
        or _has_forbidden_weight_suffix(abs_path)
        or any(_is_link_or_reparse(cur) for cur in (abs_path, *abs_path.parents))
    ):
        raise ValueError("linked or forbidden path")
    return abs_path


def input_path(value, endings):
    path = Path(value)
    if not path.name.lower().endswith(endings):
        raise ValueError("invalid input path or extension")
    abs_path = _preflight_path_chain(path)
    real = abs_path.resolve(strict=True)
    if (
        not real.is_file()
        or WEIGHT_PATH.search(str(real))
        or _has_forbidden_weight_suffix(real)
        or not real.name.lower().endswith(endings)
        or real.stat().st_nlink > 1
    ):
        raise ValueError("expected an unaliased regular input file")
    return real


def read_small_json(path, limit):
    with input_path(path, ".json").open("rb") as fh:
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise ValueError("oversize JSON file")
    return data


def verify_builder_recipe(path: Path, expert: str, families: dict[str, Family]) -> None:
    raw = read_small_json(path, 2 * 1024 * 1024)
    try:
        recipe = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_invalid_number)
    except (Reject, ValueError, RecursionError) as exc:
        raise ValueError("invalid builder recipe") from exc
    if (
        not isinstance(recipe, dict)
        or recipe.get("schema") != "orrery-wave4-corpus-recipe-v1"
        or recipe.get("expert") != expert
        or not isinstance(recipe.get("families"), list)
    ):
        raise ValueError("builder recipe mismatch")
    by_name = {
        item.get("name"): item.get("weight_millionths")
        for item in recipe["families"]
        if isinstance(item, dict)
    }
    expected = {name: fam.weight_millionths for name, fam in families.items()}
    if by_name != expected:
        raise ValueError("builder recipe families mismatch")


def records(paths):
    """One bounded physical line at a time, also for decompressed streams."""
    for value in paths:
        path = input_path(value, (".jsonl", ".jsonl.gz"))
        opener = gzip.open if path.suffix.lower() == ".gz" else open
        with opener(path, "rb") as fh:
            while raw := fh.readline(MAX_LINE + 1):
                if len(raw) > MAX_LINE:
                    while raw and not raw.endswith(b"\n"):
                        raw = fh.readline(MAX_LINE + 1)
                    yield None, "line_too_long"
                    continue
                try:
                    row = parse(raw)
                except Reject as exc:
                    yield None, str(exc)
                else:
                    yield row, None


BLOCKED_PATHS = {
    "", ".", "..", "vendor", "vendors", "vendored", "third_party", "third-party",
    "thirdparty", "generated", "node_modules", ".git", ".lake", "_build", "dist",
    "weights", "checkpoints", "models", "assets",
}
LEAK = re.compile(
    r"(?<!\w)[a-z]:[/\\]|\\\\[^\\\s]+\\|file:/|"
    r"(?:(?<![a-z0-9_./-])|(?<=/mnt/[a-z])|(?<=/var))/(?:users|home|root|tmp|mnt|private|etc)(?:/|$)|"
    r"(?<!\w)localhost\b|\b(?:127\.\d+|10\.\d+|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b|"
    r"[\w.+-]{1,64}@[\w.-]{1,190}\.[a-z]{2,24}\b|https?://[^/\s]{1,255}@|"
    r"(?:github_pat_|gh[pousr]_|hf_|sk-|glpat-|xox[baprs]-|AIza)[a-z0-9_-]{8,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"-----BEGIN [A-Z0-9 ]{0,64}PRIVATE KEY|"
    r"\bbearer\s+\S+|"
    r"(?:^|[^a-z0-9_])[\"']?(?:[a-z0-9_]{1,64}[_-])?"
    r"(?:aws_secret_access_key|db_password|password|passwd|api[_-]?key|"
    r"(?:access|auth|refresh|session)[_-]?token|client[_-]?secret|secret(?:[_-]?key)?|hf[_-]?token|authorization)"
    r"[\"']?\s*[:=]",
    re.I,
)
RESTRICTED = re.compile(
    r"\b(?:[al]?gpl|mpl|epl|sspl)(?:[-v ]?\d|\b)|general public licen[cs]e|"
    r"\bcc[- ]by(?:[- ]nc|[- ]nd|[- ]sa)|non[- ]?commercial|share[- ]?alike|no[- ]?derivatives|"
    r"\b(?:no|not for|prohibit(?:ed)?|disallow(?:ed)?)[- ]+(?:(?:ai|model|machine learning)[- ]+)?"
    r"(?:training|commercial use|ai use)|training (?:is )?(?:forbidden|prohibited|not allowed)|"
    r"copyleft|business source licen[cs]e|commons clause|all use prohibited|dual[- ]licen[cs]ed|"
    r"auto[- ]?generated|generated by (?:chatgpt|claude|copilot|gpt|an? (?:llm|ai))|do not edit",
    re.I,
)
SPDX = re.compile(r"spdx-license-identifier[ \t]*:[ \t]*([^\r\n]*)", re.I)
LICENSE_STATEMENT = re.compile(
    r"\b(?:licensed|distributed|released) under (?:the )?"
    r"(MIT\b|Apache\b|BSD\b|ISC\b|CC0\b|Creative Commons(?: Zero)?\b)",
    re.I,
)


def check_content(value, license_id):
    cleaned = unicodedata.normalize("NFKC", value)
    for _ in range(3):
        if "%" not in cleaned:
            break
        decoded = unquote(cleaned)
        if decoded == cleaned:
            break
        cleaned = decoded
    cleaned = re.sub(r"[\u200b-\u200f\ufeff]", "", cleaned)
    require(not LEAK.search(cleaned), "privacy")
    require(not RESTRICTED.search(cleaned), "restricted_terms")
    for header in SPDX.findall(cleaned):
        header = header.strip()
        for suffix in ("*/", "-/", "*)", "--!>", "-->"):
            if header.endswith(suffix):
                header = header[: -len(suffix)].strip()
                break
        require(header == license_id, "conflicting_spdx")
    for label in LICENSE_STATEMENT.findall(cleaned):
        if label.casefold() == "creative commons zero":
            label = "CC0"
        require(license_id.casefold().split("-")[0] == label.casefold(), "conflicting_license")


def validate(row, sources, families):
    require(set(row) in (FIELDS, FIELDS | {"notice"}), "fields")
    for key in sorted(row.keys() - {"checks", "num_tokens", "pii_redactions"}):
        value = row[key]
        require(
            isinstance(value, str)
            and value.strip()
            and not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]", value),
            "invalid_string",
        )
        if key not in {"text", "notice"}:
            require(
                len(value) <= 2048 and not re.search(r"[\r\n\t]", value) and value == value.strip(),
                "invalid_metadata",
            )
    family = families.get(row["family"])
    require(family is not None, "family")
    sid = row["source_id"]
    require(sid in family.sources and sid in sources, "source")
    src = sources[sid]
    require(row["revision"] == src.revision, "revision")
    require(row["license"] == row["raw_license"] == src.license in PERMISSIVE, "license")
    require(row["provenance"] == "human", "provenance")
    checks = row["checks"]
    require(
        isinstance(checks, dict) and checks.keys() == CHECKS and all(flag is True for flag in checks.values()),
        "checks",
    )
    require(type(row["num_tokens"]) is int and 16 <= row["num_tokens"] <= 8192, "token_window")
    require(type(row["pii_redactions"]) is int and 0 <= row["pii_redactions"] < 2**63, "pii_count")
    notice = row["notice_sha256"]
    require(
        re.fullmatch("[a-f0-9]{64}", notice)
        and (not src.notice_sha256 or notice == src.notice_sha256)
        and ("notice" not in row or digest(row["notice"]) == notice),
        "notice",
    )
    path = row["path"]
    require(
        not re.search(r"""[%\\:*?"<>|#]""", path)
        and not WEIGHT_PATH.search(path)
        and not BLOCKED_PATHS.intersection(path.casefold().split("/"))
        and all(part == part.strip() and not part.endswith(".") for part in path.split("/"))
        and re.fullmatch(src.path_pattern, path),
        "path",
    )
    require(row["url"] == src.url(path) and row["license_url"] == src.url(src.license_file), "evidence_url")
    for value in row.values():
        if isinstance(value, str):
            check_content(value, src.license)
    lower = row["text"].casefold()
    require(any(term in lower for term in (src.terms or family.terms)), "topic")
    group = digest(row["group_id"])
    item = digest(sid + "\0" + row["doc_id"])
    return dict(
        row,
        writer_id=f"{group}:{item}",
        text_sha256=digest(row["text"]),
        split="val" if int(group[:16], 16) % 100 == 0 else "train",
        tags=[family.tag, sid],
    )


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def fingerprints(text, widths, *, reference=False):
    """Exact text, 13-grams and complete 4–12 word references inside longer documents."""
    value = normalized(text)
    yield hashlib.sha256(("doc\0" + value).encode()).digest()
    words = re.findall(r"\w+", value)
    if reference:
        if len(words) < 4:
            return
        width = min(len(words), 13)
        widths.add(width)
        widths = (width,)
    for size in widths:
        for start in range(len(words) - size + 1):
            gram = " ".join(words[start : start + size])
            yield hashlib.sha256(("gram\0" + gram).encode()).digest()


class Index:
    """Per-build digest tables. Real runs spill to a private staging database."""

    def __init__(self, db, references):
        self.db = db
        db.execute("PRAGMA mmap_size=0")
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA cache_size=-8192")
        db.execute("CREATE TABLE seen (id BLOB PRIMARY KEY, body BLOB UNIQUE) WITHOUT ROWID")
        db.execute("CREATE TABLE heldout (hash BLOB PRIMARY KEY) WITHOUT ROWID")
        self.references = 0
        self.widths = set()
        ref_hash = hashlib.sha256()
        for path in references:
            before = self.references
            for row, error in records([path]):
                if error or not isinstance(row.get("text"), str) or not row["text"].strip():
                    raise ValueError("invalid heldout row")
                ref_hash.update(hashlib.sha256(row["text"].encode()).digest())
                hashes = fingerprints(row["text"], self.widths, reference=True)
                db.executemany("INSERT OR IGNORE INTO heldout VALUES (?)", ((fp,) for fp in hashes))
                self.references += 1
            if before == self.references:
                raise ValueError("empty heldout input")
        self.reference_digest = ref_hash.hexdigest() if self.references else None

    def check_heldout(self, row):
        if self.references:
            hashes = fingerprints(row["text"], self.widths)
            while batch := tuple(islice(hashes, 128)):
                placeholders = ",".join("?" for _ in batch)
                query = f"SELECT 1 FROM heldout WHERE hash IN ({placeholders}) LIMIT 1"
                if self.db.execute(query, batch).fetchone():
                    raise Reject("heldout_overlap")

    def add(self, row):
        item = bytes.fromhex(row["writer_id"].split(":")[1])
        content = hashlib.sha256(normalized(row["text"]).encode()).digest()
        cursor = self.db.execute("INSERT OR IGNORE INTO seen VALUES (?,?)", (item, content))
        require(cursor.rowcount == 1, "duplicate")


def file_hash(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def load_tokenizer(path):
    raw = read_small_json(path, 4 * 1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("tokenizer digest mismatch")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_str(raw.decode("utf-8"))
    tok.no_truncation()
    tok.no_padding()
    tok.encode_special_tokens = True  # Treat special-token spellings inside source as literal text.
    return tok, raw


def encode(row, tok):
    body = row["path"] + "\n" + row["text"]
    ids = tok.encode(body, add_special_tokens=False).ids
    require(len(ids) + 2 == row["num_tokens"], "token_count_mismatch")
    require(all(40 <= i < 32768 for i in ids), "reserved_token")
    require(tok.decode(ids, skip_special_tokens=False) == body, "token_roundtrip")
    return struct.pack(f"<{len(ids) + 2}H", 15, *ids, 2)


META_FIELDS = (
    "split", "doc_index", "token_offset", "token_length", "source", "id", "url",
    "licence", "family", "text_sha256", "shard", "path", "pii_redactions",
)
META_INTS = {"doc_index", "token_offset", "token_length", "pii_redactions"}


class Shard:
    """One little-endian token file and its bounded Parquet row groups."""

    def __init__(self, path, stack):
        import pyarrow as pa
        import pyarrow.parquet as pq

        self.path = path
        self.meta = path.with_suffix(".doc_meta.parquet")
        self.schema = pa.schema([
            (key, pa.int64() if key in META_INTS else pa.string())
            for key in META_FIELDS
        ])
        self.fh = stack.enter_context(path.open("xb"))
        self.writer = stack.enter_context(pq.ParquetWriter(str(self.meta), self.schema))
        self.rows = []
        self.docs = self.tokens = 0
        self.sha = hashlib.sha256()

    def add(self, row, raw, index):
        self.fh.write(raw)
        self.sha.update(raw)
        self.rows.append(
            dict(
                zip(
                    META_FIELDS,
                    (
                        row["split"], index, self.tokens, len(raw) // 2, row["source_id"], row["writer_id"],
                        row["url"], row["license"], "code", row["text_sha256"], self.path.name, row["path"],
                        row["pii_redactions"],
                    ),
                    strict=True,
                )
            )
        )
        self.tokens += len(raw) // 2
        self.docs += 1
        if len(self.rows) >= 1024:
            self.flush()

    def flush(self):
        import pyarrow as pa

        if self.rows:
            self.writer.write_table(pa.Table.from_pylist(self.rows, schema=self.schema))
            self.rows.clear()

    def finish(self):
        import pyarrow.parquet as pq

        self.flush()
        self.fh.close()
        self.writer.close()
        with pq.ParquetFile(str(self.meta)) as reader:
            if reader.metadata.num_rows != self.docs or reader.schema_arrow != self.schema:
                raise ValueError("metadata verification failed")
        if self.path.stat().st_size != self.tokens * 2 or file_hash(self.path) != self.sha.hexdigest():
            raise ValueError("token shard verification failed")
        return dict(
            filename=self.path.name,
            sha256=self.sha.hexdigest(),
            num_bytes=self.tokens * 2,
            num_tokens=self.tokens,
            raw_docs=self.docs,
            nonempty_docs=self.docs,
            doc_meta=dict(filename=self.meta.name, sha256=file_hash(self.meta), rows=self.docs),
        )


class NativeFamily:
    """Wave 4 group split with v5 code framing and format-2 manifest layout."""

    def __init__(self, directory, stack, target):
        self.directory, self.target = directory, target
        self.open = {}
        self.handles = {s: stack.enter_context(ExitStack()) for s in ("train", "val")}
        self.shards = []
        self.documents, self.tokens = Counter(), Counter()
        self.source_ids = set()
        self.licences = {}

    def close_shard(self, split):
        rec = self.open.pop(split).finish()
        self.handles[split].close()
        return rec

    def add(self, row, raw):
        split = row["split"]
        if split == "train" and split in self.open and self.open[split].tokens >= self.target:
            self.shards.append(self.close_shard(split))
        if split not in self.open:
            name = "val.bin" if split == "val" else f"train_{len(self.shards):03d}.bin"
            self.open[split] = Shard(self.directory / name, self.handles[split])
        self.open[split].add(row, raw, self.documents[split])
        self.documents[split] += 1
        self.tokens[split] += row["num_tokens"]
        self.source_ids.add(row["source_id"])
        counts = self.licences.setdefault(row["license"], Counter())
        counts.update(docs=1, tokens=row["num_tokens"])

    def finish(self, sources):
        val, train = self.documents["val"], self.documents["train"]
        if not val or not train:
            raise ValueError("native families need nonempty train and validation splits")
        val_rec = self.close_shard("val")
        self.shards.append(self.close_shard("train"))
        offset = val
        for shard in self.shards:
            shard["doc_range"] = [offset, offset + shard["raw_docs"]]
            offset += shard["raw_docs"]
        # Only the pinned tokenizer JSON is staged, with none of the optional HF sidecars.
        absent = "".join(
            f"{name}.json\0absent\n"
            for name in ("special_tokens_map", "tokenizer_build", "tokenizer_config")
        )
        manifest = {
            "format_version": 2, "schema": "orrery-v5-family-shards-v1", "family": "code",
            "dataset": "orrery-v5/code", "config": self.directory.name, "split": "train",
            "text_field": "text", "dtype": "uint16", "complete": True, "admitted": False,
            "document_format": r"<|file_sep|>{path}\n{code}<eos>",
            "file_sep_encoding": "special-token-id", "file_sep_token_id": 15,
            "tokenizer_dir": "../tokenizer", "tokenizer_json_sha256": TOKENIZER_SHA256,
            "tokenizer_sidecars_sha256": digest(absent), "vocab_size": 32768,
            "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0, "unk_token_id": 3,
            "sources": [
                dict(
                    name=sid,
                    dataset_id="github/" + sources[sid].repo,
                    revision=sources[sid].revision,
                    family="code",
                    provenance="human",
                    licence_field="per-file SPDX/header or reviewed repository notice",
                )
                for sid in sorted(self.source_ids)
            ],
            "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, val], "train": [val, train + val]},
            "doc_counts": dict(
                tokenizer_skip=0, val_raw_docs=val, val_nonempty_docs=val,
                train_raw_docs=train, train_nonempty_docs=train, total=train + val,
            ),
            "token_counts": dict(self.tokens, total=self.tokens.total()),
            "total_tokens": self.tokens.total(), "total_documents": train + val,
            "target_train_tokens": self.tokens["train"], "licence_counts": self.licences,
            "split_rule": "uint64_be(sha256(group_id_utf8)[:8]) % 100 == 0", "val_frac": 0.01,
            "doc_meta": dict(schema="orrery-v5-doc-meta-v2", columns=META_FIELDS, source_join="sources[].name"),
            "shards": dict(val=val_rec, train_shards=self.shards),
        }
        (self.directory / "manifest.json").write_bytes(dump(manifest))


class Output:
    def __init__(self, stage, stack, tokenizer_bytes, shard_tokens):
        self.stage, self.stack = stage, stack
        self.shard_tokens = shard_tokens
        self.streams, self.native = {}, {}
        if tokenizer_bytes:
            (stage / "tokenizer").mkdir()
            (stage / "tokenizer" / "tokenizer.json").write_bytes(tokenizer_bytes)

    def add(self, row, encoded):
        family = row["family"]
        directory = self.stage / family
        path = directory / (row["split"] + ".jsonl")
        if path not in self.streams:
            directory.mkdir(exist_ok=True)
            self.streams[path] = self.stack.enter_context(path.open("xb"))
        self.streams[path].write(dump(row))
        if encoded is not None:
            if family not in self.native:
                self.native[family] = NativeFamily(directory, self.stack, self.shard_tokens)
            self.native[family].add(row, encoded)

    def finish(self, sources):
        files = {}
        for path, fh in self.streams.items():
            fh.close()
            files[path.relative_to(self.stage).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
        for family, writer in self.native.items():
            writer.finish(sources)
            path = self.stage / family / "manifest.json"
            files[f"{family}/manifest.json"] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
        return files


@contextmanager
def staging(output):
    """Stage temporary files in a sibling directory and rename atomically."""
    if output is None:
        yield None
        return
    path = Path(output)
    if (
        not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", path.name)
        or path.name.endswith(".")
        or path.is_reserved()
    ):
        raise ValueError("invalid output name")
    abs_path = _preflight_path_chain(path)
    parent = abs_path.parent.resolve(strict=True)
    if _has_forbidden_weight_suffix(parent):
        raise ValueError("invalid output parent")
    target = parent / abs_path.name
    if target == LANE or os.path.lexists(target):
        raise ValueError("output must be new")
    # Inherit the parent ACL. Windows' special 0700 behavior can lock out a sandbox token.
    stage = parent / (".pack-" + uuid4().hex)
    stage.mkdir()
    try:
        yield stage
        if os.path.lexists(target) or _is_link_or_reparse(parent):
            raise ValueError("output appeared during build")
        stage.rename(target)
    except BaseException:
        if (
            stage.exists()
            and not _is_link_or_reparse(stage)
            and stage.resolve().parent == parent
            and stage.name.startswith(".pack-")
        ):
            shutil.rmtree(stage)
        raise


def build(args, expert, sources, families):
    if args.recipe is not None:
        verify_builder_recipe(Path(args.recipe), expert, families)
    if not args.dry_run and (not args.input or not args.output_dir):
        raise ValueError("build requires --input and --output-dir")
    if args.shard_tokens <= 0:
        raise ValueError("--shard-tokens must be positive")
    if args.output_dir and args.dry_run:
        _preflight_path_chain(args.output_dir)
    report = {
        "schema": "orrery-wave4-reviewed-packs-v1",
        "expert": expert,
        "dry_run": args.dry_run,
        "admitted": False,
        "plan_only": not args.input,
        "tokenizer_json_sha256": TOKENIZER_SHA256 if args.tokenizer else None,
        "shard_tokens": args.shard_tokens if args.tokenizer else None,
        "accepted": 0,
        "rejected": 0,
        "reasons": Counter(),
        "sources": {key: asdict(source) for key, source in sources.items()},
        "families": {
            key: dict(
                weight_millionths=fam.weight_millionths,
                sources=fam.sources,
                train=0,
                val=0,
                tokens=0,
            )
            for key, fam in families.items()
        },
    }
    tok, raw = load_tokenizer(args.tokenizer) if args.tokenizer else (None, None)
    if not args.input and not args.eval_reference:
        return report
    with staging(None if args.dry_run else args.output_dir) as stage:
        database = stage / ".index.sqlite" if stage else ":memory:"
        with closing(sqlite3.connect(database)) as db, ExitStack() as stack:
            if not stage:
                # A dry run never spills to disk. Stop explicitly at 256 MiB of index pages.
                db.execute("PRAGMA page_size=4096")
                db.execute("PRAGMA max_page_count=65536")
            index = Index(db, args.eval_reference)
            report.update(heldout_references=index.references, heldout_texts_sha256=index.reference_digest)
            output = Output(stage, stack, raw, args.shard_tokens) if stage else None
            for row, reason in records(args.input):
                if reason is None:
                    try:
                        packed = validate(row, sources, families)
                        index.check_heldout(packed)
                        encoded = encode(packed, tok) if tok is not None else None
                        index.add(packed)
                    except Reject as exc:
                        reason = str(exc)
                if reason is not None:
                    report["reasons"][reason] += 1
                    report["rejected"] += 1
                    continue
                if output:
                    output.add(packed, encoded)
                report["accepted"] += 1
                counts = report["families"][packed["family"]]
                counts[packed["split"]] += 1
                counts["tokens"] += packed["num_tokens"]
            if args.fail_on_reject and report["rejected"]:
                raise ValueError("rejected documents in strict mode")
            if tok is not None:
                report["missing_splits"] = [
                    name
                    for name, counts in report["families"].items()
                    if counts["tokens"] and not (counts["train"] and counts["val"])
                ]
            if output:
                if not report["accepted"]:
                    raise ValueError("empty pack")
                report["files"] = output.finish(sources)
        if stage:
            database.unlink()
            (stage / "manifest.json").write_bytes(dump(report))
    return report


def cli(argv, expert, sources, families, extensions=None):
    default_rec = default_builder_recipe_path(expert)
    parser = argparse.ArgumentParser(
        description=f"{expert} offline Wave 4 reviewed code packer",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--input", action="append", default=[], metavar="JSONL",
        help="reviewed .jsonl or .jsonl.gz in processing order (repeatable)",
    )
    parser.add_argument(
        "--recipe", type=Path, default=default_rec if default_rec.is_file() else None,
        help="Wave-4 builder recipe JSON under tools/corpus/configs/wave4_e24_e31/builders/",
    )
    parser.add_argument(
        "--eval-reference", action="append", default=[], metavar="JSONL",
        help="local heldout JSONL with a text field (repeatable)",
    )
    parser.add_argument("--output-dir", "--out", help="new output directory")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="scan without writing, or print the plan if no inputs were supplied",
    )
    parser.add_argument("--fail-on-reject", action="store_true", help="abort on any rejected row")
    parser.add_argument(
        "--tokenizer", metavar="TOKENIZER.JSON",
        help="verify pinned tok32k_ml_v2 counts and also build v5-style shards",
    )
    parser.add_argument(
        "--shard-tokens", type=int, default=SHARD_TOKENS,
        help="soft train shard target in tokens (default 64000000)",
    )
    if extensions:
        extensions.add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        if extensions:
            sources, families = extensions.configure(args)
        report = build(args, expert, sources, families)
    except (OSError, EOFError, ValueError, RuntimeError, sqlite3.Error, zlib.error, ImportError) as exc:
        # Keep private input paths and untrusted payloads out of diagnostics.
        if isinstance(exc, ImportError):
            message = "token shards require tokenizers and pyarrow"
        elif type(exc) is ValueError:
            message = str(exc)
        else:
            message = type(exc).__name__
        print(f"{expert} build failed ({message})", file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


def main(argv=None):
    return cli(argv, "E24", SOURCES, FAMILIES)


if __name__ == "__main__":
    raise SystemExit(main())
