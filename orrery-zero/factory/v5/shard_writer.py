"""Per-family token shard writer for corpus v5 (lane V5-F1).

Input is already-gated, already-tokenized documents of exactly ONE family (``stream_source`` document records plus
their token ids).  Output is one *generation* directory that ``verify_manifest`` accepts and ``PinnedShardLoader``
loads unchanged: ``manifest.json`` (format_version 2, plus a ``family`` field), ``val.bin``, ``train_NNN.bin`` and one
``<shard>.doc_meta.parquet`` sidecar per shard.

Framing (token ids always come from the tokenizer passed in, never constants):
  * prose families: ``body tokens + <eos>``;
  * ``code`` family: ``<|file_sep|> + tokens("path\\ncode") + <eos>``, exactly as ``build_multilang_shards.encode_documents``
    does it.  ``encode_bodies`` produces the body ids the same way (literal encoding, no BOS); the writer adds the
    framing ids.  A tokenizer without a ``<|file_sep|>`` token gets the separator inside the body as literal text
    (same fallback as v4), and the writer then prepends nothing.

doc_meta.parquet (one row per document, in shard order): split, doc_index (index inside its split), token_offset and
token_length (inside the shard file, framing included), source, id, url, licence, family, text_sha256, shard.
``find_documents`` returns the rows for a set of ids and/or licences so a takedown can locate and rebuild around them.

Publication is atomic.  Everything is written and fsynced in ``<family_dir>/.staging-<uuid>``, renamed to
``<family_dir>/generations/<name>`` (name = ``gen-`` + first 16 hex of the manifest digest unless the caller names it),
and only then ``<family_dir>/CURRENT.json`` is replaced (``os.replace`` of an fsynced temp file).  A reader that
resolves CURRENT.json sees either the previous complete generation or the new complete one.  A crash leaves at most a
``.staging-*`` directory (``remove_stale_staging``) or an unreferenced complete generation.  Previous generations are
never deleted here.

Split: a document goes to ``val`` when ``sha256(seed|val|doc_id)`` (first 8 bytes as a fraction) is below ``val_frac``;
``verify_manifest`` needs a non-empty validation set, so a family whose split leaves val or train empty is a hard error.
Shuffle: optional streaming shuffle over a buffer of ``shuffle_buffer`` documents with ``random.Random(seed)``; output
order is a pure function of (input order, seed, buffer size).

Memory: at most ``shuffle_buffer`` documents plus the rows of the shard being written (doc_meta) plus 8 bytes per
document for the duplicate-id check.  Never the family.

Ownership / thread affinity: one writer owns its staging directory and open file handles; use from one thread.
Not safe for two writers on the same family_dir publishing the same instant (last pointer swap wins, both generations
stay intact).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sys
import uuid
from array import array
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

import numpy as np

_FACTORY = Path(__file__).resolve().parent.parent
_REPO = _FACTORY.parent.parent
for _p in (str(_FACTORY), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from corpus_paths import checked_path  # noqa: E402
from fetch_multilang_corpus import atomic_write_json  # noqa: E402
from orrery import formats  # noqa: E402
from orrery.data_pipeline import compute_tokenizer_sha256, compute_tokenizer_sidecars_sha256  # noqa: E402
from orrery.document_prompts import encode_literal_batch  # noqa: E402

SCHEMA = "orrery-v5-family-shards-v1"
DOC_META_SCHEMA = "orrery-v5-doc-meta-v1"
POINTER_NAME = "CURRENT.json"
GENERATIONS_DIR = "generations"
STAGING_PREFIX = ".staging-"
CODE_FAMILY = "code"
FAMILIES = ("code", "web_rule", "open_licensed", "qa", "wiki", "books_pd", "textbooks", "papers", "llm_filtered")
DOC_META_COLUMNS = ("split", "doc_index", "token_offset", "token_length", "source", "id", "url", "licence",
                    "family", "text_sha256", "shard")
UINT16_MAX = 0xFFFF
DEFAULT_SHARD_TOKENS = 4_000_000
_HEX64 = frozenset("0123456789abcdef")


class ShardWriterError(ValueError):
    """Bad input or an unusable configuration; nothing is published."""


class TokenOverflowError(ShardWriterError):
    """A token id does not fit uint16 (or lies outside the tokenizer's vocabulary)."""


# --------------------------------------------------------------------------------------------------------------
# tokenizer framing helpers
# --------------------------------------------------------------------------------------------------------------
def file_sep_id(tok: Any) -> Optional[int]:
    return tok.get_vocab().get(formats.FILE_SEP)


def eos_id(tok: Any) -> int:
    i = tok.convert_tokens_to_ids(formats.EOS)
    if not isinstance(i, int) or i < 0 or i == getattr(tok, "unk_token_id", None):
        raise ShardWriterError(f"tokenizer has no {formats.EOS} token")
    return i


def encode_bodies(tok: Any, family: str, items: Sequence[tuple[Optional[str], str]]) -> list[list[int]]:
    """Body ids for ``(path, text)`` items, the way ``encode_documents`` builds them (literal encoding, no BOS).

    Code: ``path\\ncode`` (the ``<|file_sep|>`` itself is added by the writer when the tokenizer has that token).
    Prose: the text.  Pass the result to ``FamilyShardWriter.add_document``."""
    if family == CODE_FAMILY:
        sep = file_sep_id(tok)
        bodies = []
        for path, text in items:
            if not isinstance(path, str) or not path:
                raise ShardWriterError("code documents need a non-empty path")
            doc = formats.build_file_document(path, text)
            bodies.append(doc[len(formats.FILE_SEP):] if sep is not None else doc)
    else:
        bodies = [text for _path, text in items]
    return encode_literal_batch(tok, bodies)


# --------------------------------------------------------------------------------------------------------------
# durability helpers
# --------------------------------------------------------------------------------------------------------------
def _fsync_path(path: Path) -> None:
    with open(path, "rb+") as fh:
        os.fsync(fh.fileno())


def _fsync_dir(path: Path) -> None:
    """Persist directory entries.  Directories cannot be opened for fsync on Windows; there NTFS journals the rename."""
    if os.name == "nt":
        return
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_doc_meta(path: Path, rows: dict[str, list[Any]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([
        ("split", pa.string()), ("doc_index", pa.int64()), ("token_offset", pa.int64()), ("token_length", pa.int64()),
        ("source", pa.string()), ("id", pa.string()), ("url", pa.string()), ("licence", pa.string()),
        ("family", pa.string()), ("text_sha256", pa.string()), ("shard", pa.string()),
    ])
    pq.write_table(pa.table({k: rows[k] for k in DOC_META_COLUMNS}, schema=schema), str(path))
    _fsync_path(path)


def _write_pointer(family_dir: Path, generation: str, manifest_sha256: str) -> None:
    atomic_write_json(family_dir / POINTER_NAME, {"schema": SCHEMA, "generation": generation,
                                                  "manifest_sha256": manifest_sha256})
    _fsync_dir(family_dir)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------------------
# reading a published family
# --------------------------------------------------------------------------------------------------------------
def current_generation(family_dir: Path | str) -> Path:
    """The generation directory CURRENT.json points to (the previous complete one while a new one is being written)."""
    ptr = Path(family_dir) / POINTER_NAME
    if not ptr.is_file():
        raise ShardWriterError(f"{family_dir} has no {POINTER_NAME} (nothing published)")
    name = json.loads(ptr.read_text(encoding="utf-8"))["generation"]
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ShardWriterError(f"{ptr} names an invalid generation {name!r}")
    return Path(family_dir) / GENERATIONS_DIR / name


def remove_stale_staging(family_dir: Path | str) -> list[str]:
    """Delete ``.staging-*`` directories left by a crashed writer.  Call only when no writer is running on this family."""
    removed = []
    for p in sorted(Path(family_dir).glob(STAGING_PREFIX + "*")):
        if p.is_dir():
            shutil.rmtree(p)
            removed.append(p.name)
    return removed


def find_documents(family_dir: Path | str, *, ids: Optional[Iterable[str]] = None,
                   licences: Optional[Iterable[str]] = None, generation: Optional[Path | str] = None) -> list[dict[str, Any]]:
    """doc_meta rows (dicts, with the shard's ``shard`` file name) whose id is in ``ids`` OR licence is in ``licences``.

    With neither argument nothing matches.  Uses the current generation unless ``generation`` is given."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    gen = Path(generation) if generation is not None else current_generation(family_dir)
    want_ids = pa_set(ids)
    want_lic = pa_set(licences)
    out: list[dict[str, Any]] = []
    if not want_ids and not want_lic:
        return out
    manifest = json.loads((gen / "manifest.json").read_text(encoding="utf-8"))
    shards = [manifest["shards"]["val"], *manifest["shards"]["train_shards"]]
    for info in shards:
        table = pq.read_table(str(gen / info["doc_meta"]["filename"]))
        mask = None
        if want_ids:
            mask = pc.is_in(table["id"], value_set=_arrow_strings(want_ids))
        if want_lic:
            m2 = pc.is_in(table["licence"], value_set=_arrow_strings(want_lic))
            mask = m2 if mask is None else pc.or_(mask, m2)
        out.extend(table.filter(mask).to_pylist())
    return out


def pa_set(values: Optional[Iterable[str]]) -> set[str]:
    return set(values) if values is not None else set()


def _arrow_strings(values: set[str]) -> Any:
    import pyarrow as pa

    return pa.array(sorted(values), type=pa.string())


# --------------------------------------------------------------------------------------------------------------
# the writer
# --------------------------------------------------------------------------------------------------------------
class _Stream:
    """One open output file (val.bin or one train shard) with its doc_meta rows."""

    def __init__(self, path: Path, split: str) -> None:
        self.path = path
        self.split = split
        self.fh = open(path, "wb")
        self.hash = hashlib.sha256()
        self.tokens = 0
        self.docs = 0
        self.rows: dict[str, list[Any]] = {c: [] for c in DOC_META_COLUMNS}

    def add(self, raw: bytes, n_tokens: int, local_index: int, rec: Mapping[str, Any], text_sha: str) -> None:
        r = self.rows
        r["split"].append(self.split)
        r["doc_index"].append(local_index)
        r["token_offset"].append(self.tokens)
        r["token_length"].append(n_tokens)
        r["source"].append(rec["source_id"])
        r["id"].append(rec["doc_id"])
        r["url"].append(rec.get("url"))
        r["licence"].append(rec["licence"])
        r["family"].append(rec["family"])
        r["text_sha256"].append(text_sha)
        r["shard"].append(self.path.name)
        self.fh.write(raw)
        self.hash.update(raw)
        self.tokens += n_tokens
        self.docs += 1

    def finish(self) -> dict[str, Any]:
        self.fh.flush()
        os.fsync(self.fh.fileno())
        self.fh.close()
        meta_path = self.path.with_name(self.path.stem + ".doc_meta.parquet")
        _write_doc_meta(meta_path, self.rows)
        rec = {"filename": self.path.name, "num_tokens": self.tokens, "num_bytes": self.tokens * 2,
               "sha256": self.hash.hexdigest(), "raw_docs": self.docs, "nonempty_docs": self.docs,
               "doc_meta": {"filename": meta_path.name, "sha256": _file_sha256(meta_path), "rows": self.docs}}
        self.rows = {}
        return rec


class FamilyShardWriter:
    """Streams tokenized documents of ONE family into a published, loader-ready generation.

    ``sources``: ``[{"dataset_id": ..., "revision": ...}, ...]`` as pinned by the source specs (extra keys kept).
    ``gate_config_sha256``: digest of the gate configuration the documents passed (caller computes it).
    Use as a context manager (an exception aborts and removes the staging directory) or call ``close()``/``abort()``.
    """

    def __init__(self, family_dir: Path | str, tokenizer: Any, tokenizer_dir: Path | str, family: str, *,
                 sources: Sequence[Mapping[str, Any]], gate_config_sha256: str,
                 shard_tokens: int = DEFAULT_SHARD_TOKENS, val_frac: float = 0.01,
                 shuffle_buffer: int = 0, seed: int = 1337, generation: Optional[str] = None) -> None:
        if family not in FAMILIES:
            raise ShardWriterError(f"unknown family {family!r}; expected one of {FAMILIES}")
        if not sources:
            raise ShardWriterError("sources must list the dataset ids and revisions the documents came from")
        for s in sources:
            if not isinstance(s.get("dataset_id"), str) or not s["dataset_id"] or not isinstance(s.get("revision"), str) \
                    or not s["revision"]:
                raise ShardWriterError(f"every source needs dataset_id and revision, got {dict(s)!r}")
        if not (isinstance(gate_config_sha256, str) and len(gate_config_sha256) == 64 and set(gate_config_sha256) <= _HEX64):
            raise ShardWriterError("gate_config_sha256 must be 64 lowercase hex characters")
        if shard_tokens < 1:
            raise ShardWriterError(f"shard_tokens must be >= 1, got {shard_tokens}")
        if not (0.0 < val_frac < 1.0):
            raise ShardWriterError(f"val_frac must be in (0, 1), got {val_frac}")
        if shuffle_buffer < 0:
            raise ShardWriterError(f"shuffle_buffer must be >= 0, got {shuffle_buffer}")
        if generation is not None and (not generation or "/" in generation or "\\" in generation or generation.startswith(".")):
            raise ShardWriterError(f"invalid generation name {generation!r}")
        self.vocab_size = len(tokenizer)
        if self.vocab_size > UINT16_MAX + 1:
            raise TokenOverflowError(f"tokenizer vocabulary {self.vocab_size} does not fit uint16 shards")
        self.tok = tokenizer
        self.tokenizer_dir = Path(tokenizer_dir)
        self.family = family
        self.sources = [dict(s) for s in sources]
        self.gate_config_sha256 = gate_config_sha256
        self.shard_tokens = int(shard_tokens)
        self.val_frac = float(val_frac)
        self.shuffle_buffer = int(shuffle_buffer)
        self.seed = int(seed)
        self.generation_name = generation
        self.eos = eos_id(tokenizer)
        self.sep = file_sep_id(tokenizer) if family == CODE_FAMILY else None
        self.family_dir = Path(family_dir)
        checked_path(self.family_dir, for_write=True)
        self.family_dir.mkdir(parents=True, exist_ok=True)
        self.staging = self.family_dir / f"{STAGING_PREFIX}{uuid.uuid4().hex}"
        self.staging.mkdir()
        self._rng = random.Random(self.seed)
        self._buffer: list[tuple[np.ndarray, Mapping[str, Any], str]] = []
        self._val: Optional[_Stream] = None
        self._train: Optional[_Stream] = None
        self._train_records: list[dict[str, Any]] = []
        self._train_local_starts: list[int] = []
        self._n_val = 0
        self._n_train = 0
        self._id_keys = array("Q")
        self._licences: dict[str, dict[str, int]] = {}
        self._state = "open"

    # ------------------------------------------------------------------ input
    def add_document(self, tokens: Sequence[int] | np.ndarray, record: Mapping[str, Any]) -> None:
        """Add one document.  ``tokens`` are BODY ids (see ``encode_bodies``); the writer adds the framing.

        ``record``: ``doc_id``, ``source_id``, ``licence``, ``family`` (must equal this writer's), optional ``url``, and
        either ``text`` (hashed here) or ``text_sha256``.  Extra keys (``provenance``, ``upstream_file`` ...) are ignored."""
        if self._state != "open":
            raise ShardWriterError(f"writer is {self._state}")
        for key in ("doc_id", "source_id", "licence"):
            if not isinstance(record.get(key), str) or not record[key]:
                raise ShardWriterError(f"record needs a non-empty string {key!r}: {dict(record)!r}")
        if record.get("family") != self.family:
            raise ShardWriterError(f"{record.get('doc_id')}: family {record.get('family')!r} is not this writer's {self.family!r}")
        text_sha = record.get("text_sha256")
        if text_sha is None:
            text = record.get("text")
            if not isinstance(text, str):
                raise ShardWriterError(f"{record['doc_id']}: record needs text or text_sha256")
            text_sha = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
        body = np.asarray(tokens)
        if body.ndim != 1 or body.size == 0:
            raise ShardWriterError(f"{record['doc_id']}: a document needs a non-empty 1-D token list")
        if body.dtype.kind not in "iu":
            raise ShardWriterError(f"{record['doc_id']}: token ids must be integers, got dtype {body.dtype}")
        if int(body.min()) < 0 or int(body.max()) > UINT16_MAX:
            raise TokenOverflowError(
                f"{record['doc_id']}: token ids span [{int(body.min())}, {int(body.max())}], which does not fit uint16")
        if int(body.max()) >= self.vocab_size:
            raise TokenOverflowError(f"{record['doc_id']}: token id {int(body.max())} is outside the tokenizer vocabulary "
                                     f"({self.vocab_size})")
        head = [self.sep] if self.sep is not None else []
        arr = np.concatenate([np.asarray(head, dtype=np.uint16), body.astype(np.uint16), np.asarray([self.eos], dtype=np.uint16)])
        key = int.from_bytes(hashlib.sha256(record["doc_id"].encode("utf-8", "surrogatepass")).digest()[:8], "big")
        self._id_keys.append(key)
        if self.shuffle_buffer > 1:
            self._buffer.append((arr, record, text_sha))
            if len(self._buffer) > self.shuffle_buffer:
                self._emit(self._pop_random())
        else:
            self._emit((arr, record, text_sha))

    def _pop_random(self) -> tuple[np.ndarray, Mapping[str, Any], str]:
        i = self._rng.randrange(len(self._buffer))
        self._buffer[i], self._buffer[-1] = self._buffer[-1], self._buffer[i]
        return self._buffer.pop()

    # ------------------------------------------------------------------ output
    def _is_val(self, doc_id: str) -> bool:
        h = hashlib.sha256(f"{self.seed}|val|{doc_id}".encode("utf-8", "surrogatepass")).digest()
        return int.from_bytes(h[:8], "big") / float(1 << 64) < self.val_frac

    def _emit(self, item: tuple[np.ndarray, Mapping[str, Any], str]) -> None:
        arr, rec, text_sha = item
        raw = arr.astype("<u2", copy=False).tobytes()
        n = int(arr.size)
        if self._is_val(rec["doc_id"]):
            if self._val is None:
                self._val = _Stream(self.staging / "val.bin", "val")
            self._val.add(raw, n, self._n_val, rec, text_sha)
            self._n_val += 1
        else:
            if self._train is not None and self._train.tokens >= self.shard_tokens:
                self._close_train()
            if self._train is None:
                self._train = _Stream(self.staging / f"train_{len(self._train_records):03d}.bin", "train")
                self._train_local_starts.append(self._n_train)
            self._train.add(raw, n, self._n_train, rec, text_sha)
            self._n_train += 1
        lic = self._licences.setdefault(rec["licence"], {"docs": 0, "tokens": 0})
        lic["docs"] += 1
        lic["tokens"] += n

    def _close_train(self) -> None:
        assert self._train is not None
        self._train_records.append(self._train.finish())
        self._train = None

    # ------------------------------------------------------------------ lifecycle
    def abort(self) -> None:
        """Discard everything written so far.  The published family is untouched."""
        if self._state == "published":
            return
        for s in (self._val, self._train):
            if s is not None and not s.fh.closed:
                s.fh.close()
        self._val = self._train = None
        self._buffer = []
        shutil.rmtree(self.staging, ignore_errors=True)
        self._state = "aborted"

    def __enter__(self) -> "FamilyShardWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._state == "open":
            self.abort()

    def close(self) -> dict[str, Any]:
        """Finish the generation, publish it atomically and return the manifest.  On any error nothing is published."""
        if self._state != "open":
            raise ShardWriterError(f"writer is {self._state}")
        try:
            manifest, name = self._finalize()
        except BaseException:
            self.abort()
            raise
        self._state = "published"
        return {**manifest, "_generation": name}

    def _finalize(self) -> tuple[dict[str, Any], str]:
        keys = np.frombuffer(self._id_keys, dtype=np.uint64)
        if np.unique(keys).size != keys.size:
            raise ShardWriterError("duplicate (or 64-bit-colliding) document ids: deduplicate by doc_id before writing")
        while self._buffer:
            self._emit(self._pop_random())
        if self._val is None or self._n_val == 0:
            raise ShardWriterError(f"the split left no validation documents ({self._n_train} train); raise val_frac "
                                   f"or add documents (verify_manifest needs a non-empty validation set)")
        if self._train is None or self._n_train == 0:
            raise ShardWriterError(f"the split left no training documents ({self._n_val} validation); lower val_frac")
        val_rec = self._val.finish()
        self._val = None
        self._close_train()
        n_val, n_train = self._n_val, self._n_train
        for rec, start in zip(self._train_records, self._train_local_starts):
            rec["doc_range"] = [n_val + start, n_val + start + rec["raw_docs"]]
        total_tokens = val_rec["num_tokens"] + sum(r["num_tokens"] for r in self._train_records)
        train_tokens = sum(r["num_tokens"] for r in self._train_records)
        tok = self.tok
        manifest: dict[str, Any] = {
            "format_version": 2, "schema": SCHEMA, "family": self.family, "dtype": "uint16",
            "dataset": f"orrery-v5/{self.family}", "config": "v5-family", "split": "train", "text_field": "text",
            "document_format": ("<|file_sep|>{path}\\n{code}<eos>" if self.family == CODE_FAMILY else "{text}<eos>"),
            "file_sep_encoding": ("special-token-id" if self.sep is not None else "literal-bytes")
            if self.family == CODE_FAMILY else "none",
            "file_sep_token_id": self.sep,
            "tokenizer_dir": self.tokenizer_dir.name,
            "tokenizer_json_sha256": compute_tokenizer_sha256(self.tokenizer_dir),
            "tokenizer_sidecars_sha256": compute_tokenizer_sidecars_sha256(self.tokenizer_dir),
            "vocab_size": self.vocab_size, "bos_token_id": tok.bos_token_id, "eos_token_id": self.eos,
            "pad_token_id": tok.pad_token_id, "unk_token_id": tok.unk_token_id,
            "sources": self.sources, "gate_config_sha256": self.gate_config_sha256,
            "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, n_val], "train": [n_val, n_val + n_train]},
            "doc_counts": {"tokenizer_skip": 0, "val_raw_docs": n_val, "val_nonempty_docs": n_val,
                           "train_raw_docs": n_train, "train_nonempty_docs": n_train, "total": n_val + n_train},
            "token_counts": {"val": val_rec["num_tokens"], "train": train_tokens, "total": total_tokens},
            "total_tokens": total_tokens, "total_documents": n_val + n_train, "target_train_tokens": train_tokens,
            "licence_counts": {k: dict(v) for k, v in sorted(self._licences.items())},
            "shuffle": {"seed": self.seed, "scope": "buffer", "buffer_docs": self.shuffle_buffer},
            "val_frac": self.val_frac, "complete": True,
            "doc_meta": {"schema": DOC_META_SCHEMA, "columns": list(DOC_META_COLUMNS)},
            "shards": {"val": val_rec, "train_shards": self._train_records},
        }
        mp = self.staging / "manifest.json"
        atomic_write_json(mp, manifest)
        _fsync_dir(self.staging)
        manifest_sha = _file_sha256(mp)
        name = self.generation_name or f"gen-{manifest_sha[:16]}"
        gens = self.family_dir / GENERATIONS_DIR
        gens.mkdir(exist_ok=True)
        target = gens / name
        if target.exists():
            if self.generation_name is not None:
                raise ShardWriterError(f"generation {name!r} already exists; generations are immutable")
            shutil.rmtree(self.staging)  # same name = same manifest digest = same content (shards are digest-checked)
        else:
            os.rename(self.staging, target)
            _fsync_dir(gens)
        _write_pointer(self.family_dir, name, manifest_sha)
        return manifest, name
