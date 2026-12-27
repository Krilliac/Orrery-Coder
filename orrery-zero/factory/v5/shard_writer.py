"""Per-family token shard writer for corpus v5 (lane V5-F1).

Input is already-gated, already-tokenized documents of exactly ONE family (``stream_source`` document records plus
their token ids).  Output is one *generation* directory that ``verify_manifest`` accepts and ``PinnedShardLoader``
loads unchanged: ``manifest.json`` (format_version 2, plus a ``family`` field), ``val.bin``, ``train_NNN.bin`` and one
``<shard>.doc_meta.parquet`` sidecar per shard.

Framing, the same for EVERY family (the ``build_midtrain_shards`` convention, so ``doc_shuffle``, intra-document
masking, FIM and ``pack_mode`` find document boundaries; ``resolve_doc_start`` reads ``document_format`` and
``file_sep_token_id`` from the manifest and returns ``("file_sep", id)``):

    ``<|file_sep|>`` + body tokens + ``<eos>``      (code: body = tokens of ``path\\ncode``)

Both ids come from the tokenizer passed in.  A tokenizer whose ``<|file_sep|>`` is not a single special token is a hard
error (no literal fallback in v5).  ``encode_bodies`` builds the body ids (literal encoding, no BOS); the writer adds
the framing.  ``token_offset``/``token_length`` in doc_meta include the framing ids.

Special ids.  The shard-set scan (``restamp_tokenizer.scan_shard_set``, rule D1) allows ids below
``NUM_FIXED_SPECIALS`` (40) only from ``PRETRAIN_ALLOWED_LOW_IDS`` = {eos, file_sep}, which is exactly the framing; both
constants are imported from ``restamp_tokenizer``.  So the writer requires {file_sep id, eos id} to equal that set, and
refuses a BODY containing any id below 40 (a stray file_sep or eos would also split one document into two for the
loader).  Such a refusal is input validation: the writer stays usable.

Provenance linkage.  ``sources`` is a list of ``SourceSpec.to_dict()``-style entries; each needs ``name``,
``dataset_id`` and a 40-hex ``revision``, and, when it has a fixed ``licence``, ``licence_url`` and
``attribution_text``.  Every record's ``source_id`` must equal one entry's ``name``; when that entry has a fixed
``licence`` the record's licence must equal it, and when it declares a ``family`` that must be this writer's family.
``doc_meta.source`` is therefore a JOIN KEY into ``manifest.sources[*].name``, which holds the revision, licence URL and
attribution text.

doc_meta.parquet (one row per document, shard order, written in row groups as the shard grows): split, doc_index
(inside its split), token_offset, token_length, source, id, url, licence, family, text_sha256, shard, path (code only,
else null), pii_redactions (the ``ProsePiiGate`` total from the record's ``pii_redactions``; 0 = the gate ran and
redacted nothing, -1 = the record carried no count, i.e. the gate never ran: audits must treat -1 as unredacted).  ``find_documents`` returns rows for ids and/or licences after verifying the sidecar's sha256 and row count.

Publication is atomic.  Everything is written and fsynced in ``<family_dir>/.staging-<uuid>``, then verified there the
same way ``publish_generation`` verifies (``verify_manifest``, which re-reads and hashes every shard, plus every doc_meta
sidecar's sha256 and row count), renamed to ``<family_dir>/generations/<name>`` (``gen-`` + 16 hex of the manifest
digest unless named), and only then ``<family_dir>/CURRENT.json`` is replaced.  A reader sees the previous complete
generation or the new complete one.  On Windows a process holding a file open makes ``os.rename`` / ``os.replace`` fail
with PermissionError; both the staging rename and the pointer swap are retried (10 tries over about 5 s).  If the
staging rename still fails, ``close()`` keeps the finished staging directory and raises naming it; ``publish_staging``
finishes it later (re-verifies, renames, swaps the pointer).  Do not run ``remove_stale_staging`` before that.  If the
pointer swap still fails, ``close()`` raises naming the finished generation, which ``publish_generation`` re-points
later after re-checking its manifest digest and running the same verification.  If ``generations/<name>`` already
exists, the build is published by reusing it only when the name is digest-derived, its manifest is byte-identical and
it passes the full verification; otherwise (an explicit name, a different or damaged directory) the verified build is
kept in staging, ``close()`` raises naming both directories, and CURRENT.json is not touched.  ``publish_generation``
and ``publish_staging`` take the expected ``family`` and refuse a manifest of another family.  A crash leaves at most a
``.staging-*`` directory (``remove_stale_staging``) or an unreferenced complete generation
(``unreferenced_generations``).  Nothing here ever deletes a generation.

Failure.  Any exception after a document passed validation (dedup index, file write, shard roll-over) marks the writer
FAILED: its staged files may disagree with its counters, so every later ``add_document`` raises and ``close()`` aborts
(discards the staging directory) and raises.  Nothing is published.

Takedown procedure (manual, nothing is auto-deleted): ``find_documents(ids=... / licences=...)`` shows which shards of
the current generation hold the documents; rebuild the affected family from the gated stream without them into a new
generation; ``publish_generation`` the new one; after checking it, delete the old generations (``unreferenced_generations``
lists them) and any off-box copies.

Split: a document goes to ``val`` when ``sha256(split_seed|val|doc_id)`` (first 8 bytes as a fraction) is below
``val_frac``.  ``split_seed`` has a fixed default and is independent of the shuffle ``seed``; both are recorded.
``verify_manifest`` needs a non-empty validation set, so a family whose split leaves val or train empty is a hard error.
Shuffle: optional streaming shuffle over a buffer of at most ``shuffle_buffer`` documents and ``shuffle_buffer_tokens``
tokens, with ``random.Random(seed)``; output order is a pure function of (input order, seed, buffer sizes).

Memory: the shuffle buffer (token copies plus the doc_meta fields only, never the caller's record or text), one
row-group of doc_meta rows per open shard, and for duplicate-id detection EITHER the injected ``dedup`` object OR,
without one, 8 bytes per document plus a sort at close (about 0.8 GB at 100M documents).  Never the family.

Doc-id uniqueness is checked within ONE build.  The built-in path (8 bytes per document, sorted at close) is the
default.  An injected ``dedup`` index replaces it for very large builds and must be PER BUILD: every generation is a
full-family rebuild, so an index carried over from an earlier build would refuse every document of the next rebuild.
The caller gives it a fresh root for each build and deletes that root when the build fails (or once it is no longer
needed after ``close()``).  The writer calls ``dedup.seen(doc_id) -> bool``, which must record the id when it returns
False (a second call returns True).  Lane B's ``ExactDedupIndex`` does NOT have that interface: it exposes
``check_and_add(digest: bytes) -> bool`` on 20-byte SHA-1 digests (True when already present); wrap it in
``DigestDedupAdapter`` (doc id -> ``sha1(doc_id)``).  Never point it at lane B's content-dedup root, which holds text
digests (a different hash space) and must persist across builds.

Disk floor.  ``min_free_bytes`` (default 20 GiB, the same floor as ``stream_source``; 0 switches the check off) is checked
when the writer is created and again each time a train or validation file is opened.  Below it the writer raises
``DiskFloorError``: a constructor refuses to start, a running writer is marked failed (a resumable one keeps its checkpoint,
see below) and nothing is published.

Resumable builds.  Pass ``resume_id`` (``[A-Za-z0-9_-]``, up to 64 characters) and the build lives in the fixed directory
``<family_dir>/.staging-resume-<resume_id>`` instead of a random staging directory.  Every time a train shard is finished
(fsynced, sha256 recorded) the writer atomically replaces ``resume.json`` there: the manifest of finished shards, the
validation file's committed length and doc_meta parts (validation is one file for the whole build, so its doc_meta is
written as parts and merged at the end), the counters, and a digest chain over the ``(doc_id, text_sha256)`` of every
document emitted so far.  After a crash, a new writer with the same ``resume_id`` and the same configuration (checked
by a fingerprint) verifies every finished shard against ``resume.json``, deletes everything else in the directory
(partial shards, a half-written manifest, validation bytes past the checkpoint), truncates ``val.bin`` to its committed
length and exposes ``resumed_docs``, the number of documents already committed.  The caller then feeds the SAME input
again FROM THE START, in the same order: the writer re-runs its (deterministic) shuffle and routing, skips the first
``resumed_docs`` emitted documents without writing them, verifies the digest chain when the skip ends (a changed or
reordered input raises ``ShardWriterError("input differs ...")``), and continues.  Finished shards are therefore never
duplicated, truncated or rewritten, and the published generation is byte-identical to an uninterrupted build.  The cost
is that the caller re-tokenises the skipped prefix; with an injected ``dedup`` the index must be a fresh one on every
attempt, because the replay presents every document again.  ``close()`` before the replay has reached the checkpoint
raises.  A resumable writer that fails, or whose ``with`` block raises, KEEPS its directory (``abandon``); only an explicit
``abort()`` discards it.  Publishing deletes ``resume.json`` and the parts before the directory is renamed, so a generation
never contains them.  ``remove_stale_staging`` deletes resume directories too: do not call it between a crash and the resume.

Ownership / thread affinity: one writer owns its staging directory and open file handles; use from one thread.  Two
writers publishing the same family at the same instant are not coordinated (last pointer swap wins, both generations
stay intact).  Two resumable writers with the same ``resume_id`` must never run at once.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import shutil
import sys
import time
import uuid
from array import array
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np

_FACTORY = Path(__file__).resolve().parent.parent
_REPO = _FACTORY.parent.parent
for _p in (str(_FACTORY), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from corpus_paths import checked_path  # noqa: E402
from orrery import formats  # noqa: E402
from orrery.data_pipeline import (  # noqa: E402
    compute_tokenizer_sha256, compute_tokenizer_sidecars_sha256, relative_tokenizer_dir, require_plain_shard_name,
    verify_manifest)
from orrery.document_prompts import encode_literal_batch  # noqa: E402
from restamp_tokenizer import NUM_FIXED_SPECIALS, PRETRAIN_ALLOWED_LOW_IDS  # noqa: E402  (rule D1)
from v5.sft_reserve import (  # noqa: E402
    DEFAULT_RESERVE_BUCKETS, DEFAULT_RESERVE_PCT, extract_reserve_key, is_sft_reserved)

SCHEMA = "orrery-v5-family-shards-v1"
DOC_META_SCHEMA = "orrery-v5-doc-meta-v2"
RESUME_SCHEMA = "orrery-v5-shard-resume-v2"
_OLD_RESUME_SCHEMAS = ("orrery-v5-shard-resume-v1",)
RESUME_NAME = "resume.json"
STAGED_MARKER = "staged.ok"  # written once a staged build is complete and verified; see _open_resume
POINTER_NAME = "CURRENT.json"
GENERATIONS_DIR = "generations"
STAGING_PREFIX = ".staging-"
CODE_FAMILY = "code"
FAMILIES = ("code", "web_rule", "open_licensed", "qa", "wiki", "books_pd", "textbooks", "papers", "llm_filtered")
DOC_META_COLUMNS = ("split", "doc_index", "token_offset", "token_length", "source", "id", "url", "licence",
                    "family", "text_sha256", "shard", "path", "pii_redactions")
PII_NOT_RUN = -1  # doc_meta.pii_redactions when the record carries no count: "the PII gate never ran", not "clean"
UINT16_MAX = 0xFFFF
DEFAULT_MIN_FREE_BYTES = 20 * 1024 ** 3  # same floor as stream_source.DEFAULT_MIN_FREE_BYTES
DEFAULT_SHARD_TOKENS = 4_000_000
DEFAULT_SPLIT_SEED = 20261206
DEFAULT_SHUFFLE_BUFFER_TOKENS = 64_000_000
DOC_META_ROW_GROUP = 50_000
REPLACE_TRIES = 10
REPLACE_DELAY_S = 0.5
_SLEEP = time.sleep
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_RESUME_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_HEX40 = re.compile(r"[0-9a-f]{40}\Z")
_SOURCE_KEYS = ("name", "dataset_id", "revision", "family", "provenance", "licence", "licence_field", "licence_url",
                "attribution_text", "url_field", "id_field")
# Windows device names (any case, with or without an extension) and characters a Windows file name cannot hold.
_WIN_RESERVED = frozenset({"CON", "PRN", "AUX", "NUL", *(f"COM{c}" for c in "0123456789¹²³"),
                           *(f"LPT{c}" for c in "0123456789¹²³")})
_WIN_BAD_CHARS = frozenset('<>:"/\\|?*')


class ShardWriterError(ValueError):
    """Bad input or an unusable configuration; nothing is published."""


class DiskFloorError(ShardWriterError):
    """Free disk space is below the configured floor."""


class TokenOverflowError(ShardWriterError):
    """A token id does not fit uint16 (or lies outside the tokenizer's vocabulary)."""


# --------------------------------------------------------------------------------------------------------------
# tokenizer framing helpers
# --------------------------------------------------------------------------------------------------------------
def file_sep_id(tok: Any) -> int:
    """Id of ``<|file_sep|>``; it must be one special token of the tokenizer."""
    i = tok.get_vocab().get(formats.FILE_SEP)
    if i is None:
        raise ShardWriterError(f"tokenizer has no {formats.FILE_SEP} token; v5 shards need it as the document opener")
    dec = getattr(tok, "added_tokens_decoder", {}) or {}
    if not (getattr(dec.get(i), "special", False) or i in set(getattr(tok, "all_special_ids", ()))):
        raise ShardWriterError(f"{formats.FILE_SEP} (id {i}) is not a special token of this tokenizer")
    return int(i)


def eos_id(tok: Any) -> int:
    i = tok.convert_tokens_to_ids(formats.EOS)
    if not isinstance(i, int) or i < 0 or i == getattr(tok, "unk_token_id", None):
        raise ShardWriterError(f"tokenizer has no {formats.EOS} token")
    return i


def encode_bodies(tok: Any, family: str, items: Sequence[tuple[Optional[str], str]]) -> list[list[int]]:
    """Body ids for ``(path, text)`` items (literal encoding, no BOS, no framing).

    Code: ``path\\ncode``.  Prose: the text.  Pass the result to ``FamilyShardWriter.add_document``."""
    if family == CODE_FAMILY:
        bodies = []
        for path, text in items:
            if not isinstance(path, str) or not path:
                raise ShardWriterError("code documents need a non-empty path")
            bodies.append(formats.build_file_document(path, text)[len(formats.FILE_SEP):])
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


def _free_bytes(path: Path) -> int:
    """Free bytes on the volume holding ``path`` (a seam for tests)."""
    return int(shutil.disk_usage(str(path)).free)


def _write_resume(staging: Path, state: Mapping[str, Any]) -> None:
    """Atomically replace ``resume.json`` (the commit point of a finished shard): temp file, fsync, replace, fsync dir."""
    ptr = staging / RESUME_NAME
    checked_path(ptr, for_write=True)
    tmp = ptr.with_name(ptr.name + f".{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(state, fh, indent=1, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        _replace_with_retry(tmp, ptr)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    _fsync_dir(staging)


_LOG = logging.getLogger(__name__)


def _strip_resume_files(gen: Path) -> None:
    """Remove the checkpoint and the staged marker of a resumable build from a generation that was just renamed into
    place (neither is in the manifest, so the generation's verification is unaffected).  Best effort: a Windows
    scanner holding one of them must not stop the CURRENT.json swap that follows, so an OSError is only logged (the
    leftover file is harmless and ``publish_generation`` ignores it)."""
    for name in (RESUME_NAME, STAGED_MARKER):
        try:
            (gen / name).unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            _LOG.warning("could not remove %s from %s (%s); the generation is complete, the file is harmless", name, gen, exc)


def _unlink_part(path: Path) -> None:
    """Delete one merged val doc_meta part (a seam for the crash-injection test)."""
    path.unlink(missing_ok=True)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _retry_permission(op: Any, src: Path, dst: Path) -> None:
    """Run ``op(src, dst)``, retrying PermissionError (a Windows process briefly holding a file open) with bounded
    backoff: ``REPLACE_TRIES`` tries, ``REPLACE_DELAY_S`` apart.  The last PermissionError propagates."""
    for attempt in range(REPLACE_TRIES):
        try:
            op(src, dst)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            _SLEEP(REPLACE_DELAY_S)


def _replace_with_retry(src: Path, dst: Path) -> None:
    """``os.replace`` that survives a reader briefly holding ``dst`` open."""
    _retry_permission(os.replace, src, dst)


def _rename_with_retry(src: Path, dst: Path) -> None:
    """``os.rename`` of a directory that survives a scanner or indexer briefly holding a file inside it open."""
    _retry_permission(os.rename, src, dst)


def _write_pointer(family_dir: Path, generation: str, manifest_sha256: str) -> None:
    ptr = family_dir / POINTER_NAME
    checked_path(ptr, for_write=True)
    tmp = ptr.with_name(ptr.name + f".{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"schema": SCHEMA, "generation": generation, "manifest_sha256": manifest_sha256},
                  fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        _replace_with_retry(tmp, ptr)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    _fsync_dir(family_dir)


def _finish_doc_meta(path: Path) -> None:
    _fsync_path(path)


def _doc_meta_schema() -> Any:
    import pyarrow as pa

    return pa.schema([
        ("split", pa.string()), ("doc_index", pa.int64()), ("token_offset", pa.int64()), ("token_length", pa.int64()),
        ("source", pa.string()), ("id", pa.string()), ("url", pa.string()), ("licence", pa.string()),
        ("family", pa.string()), ("text_sha256", pa.string()), ("shard", pa.string()), ("path", pa.string()),
        ("pii_redactions", pa.int64()),
    ])


def _check_generation_name(name: Any) -> str:
    """A generation name is a plain directory name valid on Windows and POSIX: no leading dot, no leading or trailing
    space, no trailing dot, no ``<>:"/\\|?*`` or control characters, and not a Windows device name (``CON``, ``nul.txt``)."""
    if (not isinstance(name, str) or not name or name.startswith(".") or name != name.strip() or name.endswith(".")
            or any(c in _WIN_BAD_CHARS or ord(c) < 32 for c in name)
            or name.split(".", 1)[0].rstrip(" ").upper() in _WIN_RESERVED):
        raise ShardWriterError(f"invalid generation name {name!r}")
    try:
        require_plain_shard_name(name, Path("generation"))
    except ValueError as exc:
        raise ShardWriterError(f"invalid generation name {name!r}: {exc}") from exc
    return name


# --------------------------------------------------------------------------------------------------------------
# reading a published family
# --------------------------------------------------------------------------------------------------------------
def current_generation(family_dir: Path | str) -> Path:
    """The generation directory CURRENT.json points to, after checking symlink/reparse and manifest digest."""
    fam_dir = Path(family_dir)
    _assert_no_link_or_reparse_chain(fam_dir, label="family_dir", allowed_root=str(fam_dir))
    fam_real = os.path.realpath(str(fam_dir))
    fam_pfx = fam_real if fam_real.endswith(os.sep) else (fam_real + os.sep)
    fam_pfx_nc = os.path.normcase(fam_pfx)
    ptr = fam_dir / POINTER_NAME
    ptr_abs = os.path.realpath(_assert_no_link_or_reparse_chain(ptr, label=POINTER_NAME, allowed_root=fam_real))
    if not ptr_abs.startswith(fam_pfx) or not os.path.normcase(ptr_abs).startswith(fam_pfx_nc):
        raise ShardWriterError(f"{POINTER_NAME} escapes {fam_real}")
    if not os.path.lexists(ptr_abs):
        raise ShardWriterError(f"{family_dir} has no {POINTER_NAME} (nothing published)")
    raw_ptr = _read_confined_regular_bytes(Path(ptr_abs), label=POINTER_NAME, allowed_root=fam_dir)
    try:
        data = json.loads(raw_ptr.decode("utf-8"))
    except Exception as exc:
        raise ShardWriterError(f"malformed {POINTER_NAME} in {family_dir}: {exc}") from exc
    if not isinstance(data, dict):
        raise ShardWriterError(f"{POINTER_NAME} must be a JSON object")
    raw_gen = data.get("generation")
    if not isinstance(raw_gen, str) or not raw_gen.strip():
        raise ShardWriterError(f"{POINTER_NAME} missing valid non-empty string 'generation'")
    gen_name = _check_generation_name(raw_gen)
    gens_root = fam_dir / GENERATIONS_DIR
    _assert_no_link_or_reparse_chain(gens_root, label="generations directory", allowed_root=fam_real)
    gen = gens_root / gen_name
    _assert_no_link_or_reparse_chain(gen, label="generation directory", allowed_root=fam_real)
    mp = gen / "manifest.json"
    mp_abs = os.path.realpath(_assert_no_link_or_reparse_chain(mp, label="manifest.json", allowed_root=fam_real))
    if not mp_abs.startswith(fam_pfx) or not os.path.normcase(mp_abs).startswith(fam_pfx_nc):
        raise ShardWriterError(f"manifest.json escapes {fam_real}")
    if not os.path.lexists(mp_abs):
        raise ShardWriterError(f"{ptr} names generation {gen.name!r}, which has no manifest.json")
    raw_mp = _read_confined_regular_bytes(Path(mp_abs), label="manifest.json", allowed_root=fam_dir)
    if hashlib.sha256(raw_mp).hexdigest() != data.get("manifest_sha256"):
        raise ShardWriterError(f"{gen.name}/manifest.json does not match the manifest_sha256 recorded in {POINTER_NAME}")
    return gen


def list_generations(family_dir: Path | str) -> list[str]:
    """Names of every generation directory under the family, sorted."""
    d = Path(family_dir) / GENERATIONS_DIR
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.is_dir() else []


def unreferenced_generations(family_dir: Path | str) -> list[str]:
    """Generations CURRENT.json does not point to (previous builds, or a finished build whose pointer swap failed)."""
    ptr = Path(family_dir) / POINTER_NAME
    live = json.loads(ptr.read_text(encoding="utf-8")).get("generation") if ptr.is_file() else None
    return [n for n in list_generations(family_dir) if n != live]


def remove_stale_staging(family_dir: Path | str) -> list[str]:
    """Delete ``.staging-*`` directories left by a crashed writer.  Call only when no writer is running on this family.
    A directory that holds a finished, verified build (``staged.ok``) is skipped with a warning: use ``publish_staging``."""
    removed = []
    for p in sorted(Path(family_dir).glob(STAGING_PREFIX + "*")):
        if p.is_dir():
            if (p / STAGED_MARKER).is_file():
                _LOG.warning("%s holds a complete, verified build (%s): not removed; finish it with publish_staging", p, STAGED_MARKER)
                continue
            shutil.rmtree(p)
            removed.append(p.name)
    return removed


def publish_generation(family_dir: Path | str, name: str, *, family: str) -> Path:
    """Point CURRENT.json at an existing complete generation (after a failed swap, or to roll back / forward).

    Re-checks the generation's manifest, runs ``verify_manifest`` (every shard digest) and the doc_meta sidecars first,
    and refuses a manifest whose ``family`` is not ``family``."""
    fam_dir = Path(family_dir)
    _assert_no_link_or_reparse_chain(fam_dir, label="family_dir", allowed_root=str(fam_dir))
    fam_real = os.path.realpath(str(fam_dir))
    fam_pfx = fam_real if fam_real.endswith(os.sep) else (fam_real + os.sep)
    fam_pfx_nc = os.path.normcase(fam_pfx)
    gen_name = _check_generation_name(name)
    gens_root = fam_dir / GENERATIONS_DIR
    _assert_no_link_or_reparse_chain(gens_root, label="generations directory", allowed_root=fam_real)
    gen = gens_root / gen_name
    _assert_no_link_or_reparse_chain(gen, label="generation directory", allowed_root=fam_real)
    mp = gen / "manifest.json"
    mp_abs = os.path.realpath(_assert_no_link_or_reparse_chain(mp, label="manifest.json", allowed_root=fam_real))
    if not mp_abs.startswith(fam_pfx) or not os.path.normcase(mp_abs).startswith(fam_pfx_nc):
        raise ShardWriterError(f"manifest.json escapes {fam_real}")
    if not os.path.lexists(mp_abs):
        raise ShardWriterError(f"generation {name!r} does not exist under {family_dir}")
    with _family_publish_lock(fam_dir):
        _verify_generation_dir(gen, family=family)
        raw_mp = _read_confined_regular_bytes(Path(mp_abs), label="manifest.json", allowed_root=fam_dir)
        _write_pointer(fam_dir, gen_name, hashlib.sha256(raw_mp).hexdigest())
    return gen


def _verify_generation_dir(gen: Path, *, family: str) -> dict[str, Any]:
    """``verify_manifest`` (every shard's size and sha256), the schema, the expected ``family``, and every doc_meta
    sidecar's sha256 and row count.  Used before publishing a staging directory, before adopting an existing generation
    of the same name, and before re-pointing CURRENT.json.  Reads every shard once."""
    if family not in FAMILIES:
        raise ShardWriterError(f"unknown family {family!r}; expected one of {FAMILIES}")
    manifest = verify_manifest(gen)
    if manifest.get("schema") != SCHEMA:
        raise ShardWriterError(f"{gen.name}: manifest schema {manifest.get('schema')!r} is not {SCHEMA!r}")
    if manifest.get("family") != family:
        raise ShardWriterError(f"{gen.name}: manifest family {manifest.get('family')!r} is not {family!r}")
    for info in _shard_infos(manifest):
        _check_doc_meta(gen, info)
    return manifest


def publish_staging(family_dir: Path | str, staging_name: str, name: Optional[str] = None, *, family: str) -> Path:
    """Finish a build whose staging rename failed: verify ``<family_dir>/<staging_name>`` like ``publish_generation``,
    rename it to ``generations/<name>`` (default ``gen-`` + 16 hex of its manifest digest), then swap CURRENT.json.

    A staging directory that fails verification (including a manifest ``family`` other than ``family``), or whose
    target name already exists, is left in place and an error is raised.  Call only when no writer is running on this family.  Manual equivalent: rename the directory into
    ``generations/`` yourself, then ``publish_generation``."""
    family_dir = Path(family_dir)
    if not isinstance(staging_name, str) or not staging_name.startswith(STAGING_PREFIX):
        raise ShardWriterError(f"{staging_name!r} is not a {STAGING_PREFIX}* directory name")
    try:
        require_plain_shard_name(staging_name, Path("staging"))
    except ValueError as exc:
        raise ShardWriterError(f"invalid staging directory name {staging_name!r}: {exc}") from exc
    fam_real = os.path.realpath(str(family_dir))
    fam_pfx = fam_real if fam_real.endswith(os.sep) else (fam_real + os.sep)
    fam_pfx_nc = os.path.normcase(fam_pfx)
    staging = family_dir / staging_name
    _assert_no_link_or_reparse_chain(staging, label="staging directory", allowed_root=fam_real)
    mp = staging / "manifest.json"
    mp_abs = os.path.realpath(_assert_no_link_or_reparse_chain(mp, label="manifest.json", allowed_root=fam_real))
    if not mp_abs.startswith(fam_pfx) or not os.path.normcase(mp_abs).startswith(fam_pfx_nc):
        raise ShardWriterError(f"manifest.json escapes {fam_real}")
    if not os.path.lexists(mp_abs):
        raise ShardWriterError(f"{staging_name} under {family_dir} has no manifest.json (not a finished build)")
    with _family_publish_lock(family_dir):
        _verify_generation_dir(staging, family=family)
        manifest_sha = hashlib.sha256(_read_confined_regular_bytes(Path(mp_abs), label="manifest.json", allowed_root=family_dir)).hexdigest()
        name = _check_generation_name(name) if name is not None else f"gen-{manifest_sha[:16]}"
        gens = family_dir / GENERATIONS_DIR
        gens_real = os.path.realpath(_assert_no_link_or_reparse_chain(gens, label="generations directory", allowed_root=fam_real))
        if not gens_real.startswith(fam_pfx) or not os.path.normcase(gens_real).startswith(fam_pfx_nc):
            raise ShardWriterError(f"generations directory escapes {fam_real}")
        os.makedirs(gens_real, exist_ok=True)
        gens = Path(gens_real)
        target = gens / name
        if target.exists():
            raise ShardWriterError(f"generation {name!r} already exists; {staging_name} was left in place")
        _rename_with_retry(staging, target)
        _strip_resume_files(target)
        _fsync_dir(gens)
        _write_pointer(family_dir, name, manifest_sha)
    return target


def _shard_infos(manifest: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [manifest["shards"]["val"], *manifest["shards"]["train_shards"]]


def _check_doc_meta(gen: Path, info: Mapping[str, Any]) -> Path:
    import pyarrow.parquet as pq

    meta = info.get("doc_meta")
    if not isinstance(meta, dict):
        raise ShardWriterError(f"{info.get('filename')}: no doc_meta record in the manifest")
    require_plain_shard_name(meta["filename"], gen / "manifest.json")
    path = gen / meta["filename"]
    if not path.is_file():
        raise ShardWriterError(f"doc_meta {meta['filename']} is missing from {gen.name}")
    if _file_sha256(path) != meta["sha256"]:
        raise ShardWriterError(f"doc_meta {meta['filename']} does not match its manifest sha256")
    if pq.ParquetFile(str(path)).metadata.num_rows != int(meta["rows"]) or int(meta["rows"]) != int(info["raw_docs"]):
        raise ShardWriterError(f"doc_meta {meta['filename']} row count does not match the manifest")
    return path


_FIND_DOCS_BATCH_SIZE = 256


def find_documents(
    family_dir: Path | str,
    *,
    ids: Optional[Iterable[str]] = None,
    licences: Optional[Iterable[str]] = None,
    generation: Optional[Path | str] = None,
    max_results: Optional[int] = None,
    batch_size: int = _FIND_DOCS_BATCH_SIZE,
) -> list[dict[str, Any]]:
    """doc_meta rows (dicts, including the shard file name) whose id is in ``ids`` OR licence is in ``licences``.

    With neither argument nothing matches.  Uses the current generation unless ``generation`` is given.  Each sidecar's
    sha256 and row count are verified before it is read.  When ``max_results`` is given, stops collecting once that
    many matching rows are gathered using bounded ``iter_batches`` scans so broad licence queries stay bounded."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if max_results is not None and (isinstance(max_results, bool) or not isinstance(max_results, int) or max_results < 1):
        raise ShardWriterError(f"max_results must be a positive integer, got {max_results!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ShardWriterError(f"batch_size must be a positive integer, got {batch_size!r}")
    eff_batch = min(batch_size, max_results) if max_results is not None else batch_size
    gen = Path(generation) if generation is not None else current_generation(family_dir)
    want_ids = set(ids) if ids is not None else set()
    want_lic = set(licences) if licences is not None else set()
    if not want_ids and not want_lic:
        return []
    manifest = json.loads((gen / "manifest.json").read_text(encoding="utf-8"))
    id_set = _arrow_strings(want_ids) if want_ids else None
    lic_set = _arrow_strings(want_lic) if want_lic else None
    out: list[dict[str, Any]] = []
    for info in _shard_infos(manifest):
        meta_path = _check_doc_meta(gen, info)
        pf = pq.ParquetFile(str(meta_path))
        if pf.metadata is None or pf.metadata.num_row_groups < 0:
            raise ShardWriterError(f"Invalid parquet metadata for {meta_path}")
        for batch in pf.iter_batches(batch_size=eff_batch):
            mask = None
            if id_set is not None:
                mask = pc.is_in(batch.column("id"), value_set=id_set)
            if lic_set is not None:
                m2 = pc.is_in(batch.column("licence"), value_set=lic_set)
                mask = m2 if mask is None else pc.or_(mask, m2)
            filtered = batch.filter(mask)
            if filtered.num_rows == 0:
                continue
            if max_results is not None:
                remaining = max_results - len(out)
                if remaining <= 0:
                    return out
                if filtered.num_rows > remaining:
                    filtered = filtered.slice(0, remaining)
                out.extend(filtered.to_pylist())
                if len(out) >= max_results:
                    return out
            else:
                out.extend(filtered.to_pylist())
    return out


def _arrow_strings(values: set[str]) -> Any:
    import pyarrow as pa

    return pa.array(sorted(values), type=pa.string())


# --------------------------------------------------------------------------------------------------------------
# the writer
# --------------------------------------------------------------------------------------------------------------
class _Meta:
    """The only per-document fields kept after ``add_document`` returns (no record, no text)."""

    __slots__ = ("doc_id", "source", "url", "licence", "family", "path", "text_sha", "pii")

    def __init__(self, doc_id: str, source: str, url: Optional[str], licence: str, family: str,
                 path: Optional[str], text_sha: str, pii: int = PII_NOT_RUN) -> None:
        self.doc_id, self.source, self.url, self.licence = doc_id, source, url, licence
        self.family, self.path, self.text_sha, self.pii = family, path, text_sha, pii


class _Stream:
    """One open output file (val.bin or one train shard); its doc_meta rows are flushed in row groups."""

    def __init__(self, path: Path, split: str, *, segmented: bool = False,
                 resume: Optional[Mapping[str, Any]] = None) -> None:
        """``segmented``: doc_meta rows go to closed ``*.doc_meta.partNNNNN.parquet`` files (each fsynced when written)
        that ``finish`` merges, so a crash never leaves an unreadable parquet footer.  ``resume``: reopen ``path`` at
        its committed state ({bytes, tokens, docs, parts}): bytes past the commit are cut off, the hash is rebuilt."""
        self.path = path
        self.split = split
        self.segmented = segmented or resume is not None
        self.parts: list[str] = []
        self.part_sha256: list[str] = []
        self.hash = hashlib.sha256()
        self.tokens = 0
        self.docs = 0
        if resume is None:
            self.fh = open(path, "wb")
        else:
            committed = int(resume["bytes"])
            if not path.is_file() or path.stat().st_size < committed:
                raise ShardWriterError(f"{path.name} is shorter than the {committed} bytes the checkpoint committed")
            self.fh = open(path, "r+b")
            left = committed
            while left:
                chunk = self.fh.read(min(left, 1 << 22))
                self.hash.update(chunk)
                left -= len(chunk)
            if self.hash.hexdigest() != resume["sha256"]:
                self.fh.close()
                raise ShardWriterError(f"the first {committed} bytes of {path.name} do not match the checkpoint's sha256: "
                                       f"the committed validation data was damaged")
            self.fh.truncate(committed)
            self.fh.seek(committed)
            self.tokens, self.docs = int(resume["tokens"]), int(resume["docs"])
            self.parts, self.part_sha256 = list(resume["parts"]), list(resume["part_sha256"])
        self.meta_path = path.with_name(path.stem + ".doc_meta.parquet")
        self._pq: Any = None
        self._rows: dict[str, list[Any]] = {c: [] for c in DOC_META_COLUMNS}

    def add(self, raw: bytes, n_tokens: int, local_index: int, m: _Meta) -> None:
        """Write the bytes first; the doc_meta row and the counters change only after the write returned.  A failed
        write can still leave a partial write in the file, so the owning writer marks itself failed on any exception."""
        self.fh.write(raw)
        self.hash.update(raw)
        r = self._rows
        r["split"].append(self.split)
        r["doc_index"].append(local_index)
        r["token_offset"].append(self.tokens)
        r["token_length"].append(n_tokens)
        r["source"].append(m.source)
        r["id"].append(m.doc_id)
        r["url"].append(m.url)
        r["licence"].append(m.licence)
        r["family"].append(m.family)
        r["text_sha256"].append(m.text_sha)
        r["shard"].append(self.path.name)
        r["path"].append(m.path)
        r["pii_redactions"].append(m.pii)
        self.tokens += n_tokens
        self.docs += 1
        if len(r["id"]) >= DOC_META_ROW_GROUP:
            self._flush()

    def _flush(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        if not self._rows["id"]:
            return
        schema = _doc_meta_schema()
        table = pa.table({k: self._rows[k] for k in DOC_META_COLUMNS}, schema=schema)
        if self.segmented:
            part = self.path.with_name(f"{self.path.stem}.doc_meta.part{len(self.parts):05d}.parquet")
            pq.write_table(table, str(part))
            _fsync_path(part)
            self.parts.append(part.name)
            self.part_sha256.append(_file_sha256(part))
        else:
            if self._pq is None:
                self._pq = pq.ParquetWriter(str(self.meta_path), schema)
            self._pq.write_table(table)
        self._rows = {c: [] for c in DOC_META_COLUMNS}

    def checkpoint(self) -> dict[str, Any]:
        """Make everything added so far durable and return the committed state (segmented streams only)."""
        self.fh.flush()
        os.fsync(self.fh.fileno())
        self._flush()
        return {"bytes": self.fh.tell(), "tokens": self.tokens, "docs": self.docs, "parts": list(self.parts),
                "part_sha256": list(self.part_sha256), "sha256": self.hash.hexdigest()}

    def close_quietly(self) -> None:
        for closer in (self.fh.close, getattr(self._pq, "close", None)):
            try:
                if closer is not None:
                    closer()
            except Exception:
                pass

    def finish(self) -> dict[str, Any]:
        self.fh.flush()
        os.fsync(self.fh.fileno())
        self.fh.close()
        self._flush()
        if self.segmented:
            import pyarrow as pa
            import pyarrow.parquet as pq

            # Re-cut the parts into the same row groups an unsegmented stream writes (DOC_META_ROW_GROUP rows each), so
            # a resumed build is byte-identical to an uninterrupted one. Memory: one part plus a carry of < one group.
            schema = _doc_meta_schema()
            with pq.ParquetWriter(str(self.meta_path), schema) as out:
                carry = None
                for name in self.parts:
                    t = pq.read_table(str(self.path.with_name(name)), schema=schema)
                    carry = t if carry is None else pa.concat_tables([carry, t])
                    while carry.num_rows >= DOC_META_ROW_GROUP:
                        out.write_table(carry.slice(0, DOC_META_ROW_GROUP))
                        carry = carry.slice(DOC_META_ROW_GROUP)
                if carry is not None and carry.num_rows:
                    out.write_table(carry)
        else:
            self._pq.close()
        _finish_doc_meta(self.meta_path)
        return {"filename": self.path.name, "num_tokens": self.tokens, "num_bytes": self.tokens * 2,
                "sha256": self.hash.hexdigest(), "raw_docs": self.docs, "nonempty_docs": self.docs,
                "doc_meta": {"filename": self.meta_path.name, "sha256": _file_sha256(self.meta_path), "rows": self.docs}}


def _validate_sources(sources: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not sources:
        raise ShardWriterError("sources must list the datasets (name, dataset_id, revision ...) the documents came from")
    out: list[dict[str, Any]] = []
    names: set[str] = set()
    for s in sources:
        for key in ("name", "dataset_id"):
            if not isinstance(s.get(key), str) or not s[key]:
                raise ShardWriterError(f"every source needs a non-empty {key!r}, got {dict(s)!r}")
        if not isinstance(s.get("revision"), str) or _HEX40.match(s["revision"]) is None:
            raise ShardWriterError(f"source {s['name']!r}: revision must be a 40-character lowercase hex commit SHA")
        if s["name"] in names:
            raise ShardWriterError(f"duplicate source name {s['name']!r}")
        names.add(s["name"])
        if s.get("licence") is not None:
            for key in ("licence_url", "attribution_text"):
                if not isinstance(s.get(key), str) or not s[key].strip():
                    raise ShardWriterError(f"source {s['name']!r} has a fixed licence, so it needs {key!r}")
        out.append({k: s[k] for k in _SOURCE_KEYS if k in s})
    return out


class DigestDedupAdapter:
    """``seen(doc_id)`` on top of a digest index such as lane B's ``ExactDedupIndex``.

    The index must provide ``check_and_add(digest: bytes) -> bool``: True when the 20-byte digest was already present,
    otherwise it records the digest and returns False.  The digest is ``sha1(doc_id as UTF-8)``.  The adapter owns no
    state beyond the reference; the caller owns the index and its commits (see "Injected dedup" in the module
    docstring).  Same thread affinity as the index (lane B: one thread)."""

    __slots__ = ("index",)

    def __init__(self, index: Any) -> None:
        if not callable(getattr(index, "check_and_add", None)):
            raise ShardWriterError("DigestDedupAdapter needs an index with check_and_add(digest: bytes) -> bool")
        self.index = index

    @staticmethod
    def digest(doc_id: str) -> bytes:
        return hashlib.sha1(doc_id.encode("utf-8", "surrogatepass")).digest()

    def seen(self, doc_id: str) -> bool:
        result = self.index.check_and_add(self.digest(doc_id))
        if not isinstance(result, (bool, np.bool_)):
            raise ShardWriterError(f"check_and_add returned {type(result).__name__}, expected bool")
        return bool(result)


class FamilyShardWriter:
    """Streams tokenized documents of ONE family into a published, loader-ready generation.

    ``sources``: see the module docstring.  ``gate_config_sha256``: digest of the gate configuration the documents
    passed.  ``dedup``: optional PER-BUILD object with ``seen(doc_id) -> bool`` (records the id when returning False);
    wrap lane B's index (fresh root per build) in ``DigestDedupAdapter``.  ``generation``: an explicit name, refused
    if it already exists (checked here and again before publishing).
    Use as a context manager: leaving the block without ``close()`` aborts and raises ``ShardWriterError`` (an exception
    inside the block aborts and propagates).  The published family is never touched by an abort.
    ``state``: ``open`` -> ``published``, or ``failed`` / ``aborted``, or ``staged`` (finished build kept in its
    staging directory after the rename failed or the target name was taken) / ``renamed`` (generation complete,
    pointer swap failed).
    """

    def __init__(self, family_dir: Path | str, tokenizer: Any, tokenizer_dir: Path | str, family: str, *,
                 sources: Sequence[Mapping[str, Any]], gate_config_sha256: str,
                 shard_tokens: int = DEFAULT_SHARD_TOKENS, val_frac: float = 0.01,
                 shuffle_buffer: int = 0, shuffle_buffer_tokens: int = DEFAULT_SHUFFLE_BUFFER_TOKENS,
                 seed: int = 1337, split_seed: int = DEFAULT_SPLIT_SEED, generation: Optional[str] = None,
                 dedup: Any = None, min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
                 resume_id: Optional[str] = None,
                 sft_reserve_pct: int = DEFAULT_RESERVE_PCT,
                 on_sft_reserved: Optional[Callable[[Mapping[str, Any], str], None]] = None) -> None:
        if family not in FAMILIES:
            raise ShardWriterError(f"unknown family {family!r}; expected one of {FAMILIES}")
        self.sources = _validate_sources(sources)
        self._source_names = {s["name"] for s in self.sources}
        if not (isinstance(gate_config_sha256, str) and _HEX64.match(gate_config_sha256)):
            raise ShardWriterError("gate_config_sha256 must be 64 lowercase hex characters")
        if shard_tokens < 1:
            raise ShardWriterError(f"shard_tokens must be >= 1, got {shard_tokens}")
        if not (0.0 < val_frac < 1.0):
            raise ShardWriterError(f"val_frac must be in (0, 1), got {val_frac}")
        if shuffle_buffer < 0 or shuffle_buffer_tokens < 1:
            raise ShardWriterError("shuffle_buffer must be >= 0 and shuffle_buffer_tokens >= 1")
        if dedup is not None and not callable(getattr(dedup, "seen", None)):
            raise ShardWriterError("dedup must provide seen(doc_id) -> bool")
        if isinstance(min_free_bytes, bool) or not isinstance(min_free_bytes, int) or min_free_bytes < 0:
            raise ShardWriterError("min_free_bytes must be a non-negative integer")
        if resume_id is not None and (not isinstance(resume_id, str) or _RESUME_ID.match(resume_id) is None):
            raise ShardWriterError("resume_id must be 1 to 64 characters of [A-Za-z0-9_-], starting with a letter or digit")
        if (isinstance(sft_reserve_pct, bool) or not isinstance(sft_reserve_pct, int)
                or not (0 <= sft_reserve_pct < DEFAULT_RESERVE_BUCKETS)):
            raise ShardWriterError(
                f"sft_reserve_pct must be an integer in [0, {DEFAULT_RESERVE_BUCKETS}), got {sft_reserve_pct!r}")
        if on_sft_reserved is not None and not callable(on_sft_reserved):
            raise ShardWriterError("on_sft_reserved must be callable or None")
        if generation is not None:
            _check_generation_name(generation)
            if (Path(family_dir) / GENERATIONS_DIR / generation).exists():
                raise ShardWriterError(f"generation {generation!r} already exists under {family_dir}; generations are "
                                       f"immutable")
        self.vocab_size = len(tokenizer)
        if self.vocab_size > UINT16_MAX + 1:
            raise TokenOverflowError(f"tokenizer vocabulary {self.vocab_size} does not fit uint16 shards")
        self.tok = tokenizer
        self.tokenizer_dir = Path(tokenizer_dir)
        self.family = family
        self.gate_config_sha256 = gate_config_sha256
        self.shard_tokens = int(shard_tokens)
        self.val_frac = float(val_frac)
        self.shuffle_buffer = int(shuffle_buffer)
        self.shuffle_buffer_tokens = int(shuffle_buffer_tokens)
        self.seed = int(seed)
        self.split_seed = int(split_seed)
        self.generation_name = generation
        self.dedup = dedup
        self.sft_reserve_pct = int(sft_reserve_pct)
        self._on_sft_reserved = on_sft_reserved
        self._n_sft_reserved = 0
        self._sft_reserved_tokens = 0
        self.eos = eos_id(tokenizer)
        self.sep = file_sep_id(tokenizer)
        if (self.sep != formats.SPECIAL_TOKEN_IDS[formats.FILE_SEP] or self.eos != formats.EOS_ID
                or {self.sep, self.eos} != set(PRETRAIN_ALLOWED_LOW_IDS)):
            raise ShardWriterError(
                f"framing ids file_sep={self.sep}, eos={self.eos} are not the ids shard-set rule D1 allows below "
                f"{NUM_FIXED_SPECIALS} ({sorted(PRETRAIN_ALLOWED_LOW_IDS)}); this tokenizer does not use the fixed "
                f"special-token layout")
        self._source_by_name = {s["name"]: s for s in self.sources}
        self.family_dir = Path(family_dir)
        checked_path(self.family_dir, for_write=True)
        self.family_dir.mkdir(parents=True, exist_ok=True)
        self.min_free_bytes = int(min_free_bytes)
        self._check_disk("starting")
        # Relative to the FINAL location generations/<name>: same depth for every name.
        self._tok_rel = relative_tokenizer_dir(self.tokenizer_dir, self.family_dir / GENERATIONS_DIR / "x")
        self._resumable = resume_id is not None
        self.staging = self.family_dir / (f"{STAGING_PREFIX}resume-{resume_id}" if self._resumable
                                          else f"{STAGING_PREFIX}{uuid.uuid4().hex}")
        self._rng = random.Random(self.seed)
        self._buffer: list[tuple[np.ndarray, _Meta]] = []
        self._buffer_tokens = 0
        self._val: Optional[_Stream] = None
        self._train: Optional[_Stream] = None
        self._train_records: list[dict[str, Any]] = []
        self._train_local_starts: list[int] = []
        self._n_val = 0
        self._n_train = 0
        self._id_keys = array("Q")
        self._licences: dict[str, dict[str, int]] = {}
        self._state = "open"
        self._failure = ""
        self._emitted = 0                       # documents emitted (to val or train) so far, replayed ones included
        self._chain = hashlib.sha256()          # digest chain over (doc_id, text_sha256) of the emitted documents
        self._skip = 0                          # committed documents the replay must still skip
        self._expect_digest = ""
        self.resumed_docs = 0                   # documents a resumed build had already committed
        self._val_part_files: list[str] = []
        if self._resumable:
            self._open_resume()
        else:
            self.staging.mkdir()

    @property
    def state(self) -> str:
        return self._state

    @property
    def sft_reserved_docs(self) -> int:
        return self._n_sft_reserved

    @property
    def sft_reserved_tokens(self) -> int:
        return self._sft_reserved_tokens

    def _check_disk(self, what: str) -> None:
        if self.min_free_bytes > 0:
            free = _free_bytes(self.family_dir)
            if free < self.min_free_bytes:
                raise DiskFloorError(f"{free / 1024 ** 3:.1f} GiB free under {self.family_dir} is below the floor of "
                                     f"{self.min_free_bytes / 1024 ** 3:.1f} GiB (min_free_bytes) while {what}")

    def _fingerprint(self) -> str:
        cfg = {"family": self.family, "shard_tokens": self.shard_tokens, "val_frac": self.val_frac,
               "shuffle_buffer": self.shuffle_buffer, "shuffle_buffer_tokens": self.shuffle_buffer_tokens,
               "seed": self.seed, "split_seed": self.split_seed, "sources": self.sources,
               "gate_config_sha256": self.gate_config_sha256, "sep": self.sep, "eos": self.eos,
               "vocab_size": self.vocab_size, "tokenizer_json_sha256": compute_tokenizer_sha256(self.tokenizer_dir),
               "doc_meta": DOC_META_SCHEMA, "generation": self.generation_name,
               "sft_reserve_pct": self.sft_reserve_pct}
        return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()

    def _open_resume(self) -> None:
        """Fresh start (nothing durable yet) or restore the committed state of an interrupted build."""
        rp = self.staging / RESUME_NAME
        if (self.staging / STAGED_MARKER).is_file():
            raise ShardWriterError(
                f"{self.staging.name} holds a COMPLETE, verified build whose rename to {GENERATIONS_DIR}/ failed; it is "
                f"not rebuilt or wiped. Finish it with {self._staging_call()}, then use a new resume_id")
        if not rp.is_file():
            shutil.rmtree(self.staging, ignore_errors=True)  # no checkpoint: nothing in here is committed
            self.staging.mkdir()
            return
        st = json.loads(rp.read_text(encoding="utf-8"))
        if st.get("schema") in _OLD_RESUME_SCHEMAS:
            raise ShardWriterError(f"{rp} has the old resume schema {st.get('schema')!r} (current {RESUME_SCHEMA!r}); an "
                                   f"old checkpoint cannot be resumed: remove {self.staging} and rebuild")
        if st.get("schema") != RESUME_SCHEMA:
            raise ShardWriterError(f"{rp} has schema {st.get('schema')!r}, expected {RESUME_SCHEMA!r}")
        if st.get("fingerprint") != self._fingerprint():
            raise ShardWriterError(f"{self.staging.name} was started with a different configuration (family, shard "
                                   f"size, split, shuffle, sources, gate config or tokenizer); use another resume_id or "
                                   f"remove the directory")
        keep = {RESUME_NAME}
        for rec in st["train_records"]:
            for name, digest in ((rec["filename"], rec["sha256"]), (rec["doc_meta"]["filename"], rec["doc_meta"]["sha256"])):
                require_plain_shard_name(name, rp)
                f = self.staging / name
                if not f.is_file() or _file_sha256(f) != digest:
                    raise ShardWriterError(f"finished shard file {name} does not match the checkpoint in {rp}; remove "
                                           f"{self.staging} to rebuild from scratch")
                keep.add(name)
        val = st.get("val")
        if val is not None:
            if len(val["parts"]) != len(val["part_sha256"]):
                raise ShardWriterError(f"{rp}: validation parts and their digests differ in number")
            for name, digest in zip(val["parts"], val["part_sha256"]):
                require_plain_shard_name(name, rp)
                f = self.staging / name
                if not f.is_file() or _file_sha256(f) != digest:
                    raise ShardWriterError(f"validation doc_meta part {name} does not match the checkpoint in {rp}; remove "
                                           f"{self.staging} to rebuild from scratch")
            keep.update({"val.bin", *val["parts"]})
        for p in self.staging.iterdir():  # partial shards, half-finished finalisation, parts past the checkpoint
            if p.name not in keep:
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()
        if val is not None:
            self._val = _Stream(self.staging / "val.bin", "val", resume=val)
        self._train_records = list(st["train_records"])
        self._train_local_starts = [int(x) for x in st["train_local_starts"]]
        self._n_val, self._n_train = int(st["n_val"]), int(st["n_train"])
        self._licences = {k: dict(v) for k, v in st["licences"].items()}
        self._skip = self.resumed_docs = int(st["emitted"])
        self._expect_digest = st["emit_digest"]

    def _write_checkpoint(self) -> None:
        """Called right after a train shard was finished: everything it commits is already on disk."""
        val = self._val.checkpoint() if self._val is not None else None
        _write_resume(self.staging, {
            "schema": RESUME_SCHEMA, "fingerprint": self._fingerprint(), "emitted": self._emitted,
            "emit_digest": self._chain.hexdigest(), "n_val": self._n_val, "n_train": self._n_train,
            "train_records": self._train_records, "train_local_starts": self._train_local_starts,
            "licences": self._licences, "val": val})

    def _mark_failed(self, exc: BaseException) -> None:
        """The staged files may no longer match the counters: refuse every later add and make close() abort."""
        self._state = "failed"
        self._failure = f"{type(exc).__name__}: {exc}"

    # ------------------------------------------------------------------ input
    def add_document(self, tokens: Sequence[int] | np.ndarray, record: Mapping[str, Any]) -> None:
        """Add one document.  ``tokens`` are BODY ids (see ``encode_bodies``); the writer adds the framing.

        ``record``: ``doc_id``, ``source_id`` (a ``name`` in ``sources``), ``licence``, ``family`` (this writer's),
        optional ``url`` and ``path`` (code), and either ``text`` (hashed here, not kept) or ``text_sha256``.

        A ``ShardWriterError`` raised before the dedup check (bad record, bad body, duplicate id) leaves the writer
        usable.  Any exception after it (dedup index error, I/O error) marks the writer failed."""
        if self._state != "open":
            why = f" ({self._failure}); close() aborts and nothing is published" if self._state == "failed" else ""
            raise ShardWriterError(f"writer is {self._state}{why}")
        for key in ("doc_id", "source_id", "licence"):
            if not isinstance(record.get(key), str) or not record[key]:
                raise ShardWriterError(f"record needs a non-empty string {key!r}")
        doc_id = record["doc_id"]
        if record["source_id"] not in self._source_names:
            raise ShardWriterError(f"{doc_id}: source_id {record['source_id']!r} has no entry in sources "
                                   f"({sorted(self._source_names)})")
        if record.get("family") != self.family:
            raise ShardWriterError(f"{doc_id}: family {record.get('family')!r} is not this writer's {self.family!r}")
        src = self._source_by_name[record["source_id"]]
        if src.get("licence") is not None and record["licence"] != src["licence"]:
            raise ShardWriterError(f"{doc_id}: licence {record['licence']!r} differs from source {src['name']!r}'s "
                                   f"fixed licence {src['licence']!r}")
        if src.get("family") is not None and src["family"] != self.family:
            raise ShardWriterError(f"{doc_id}: source {src['name']!r} declares family {src['family']!r}, not this "
                                   f"writer's {self.family!r}")
        text_sha = record.get("text_sha256")
        if text_sha is None:
            text = record.get("text")
            if not isinstance(text, str):
                raise ShardWriterError(f"{doc_id}: record needs text or text_sha256")
            text_sha = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
        elif not (isinstance(text_sha, str) and _HEX64.match(text_sha)):
            raise ShardWriterError(f"{doc_id}: text_sha256 must be 64 lowercase hex characters")
        body = np.asarray(tokens)
        if body.ndim != 1 or body.size == 0:
            raise ShardWriterError(f"{doc_id}: a document needs a non-empty 1-D token list")
        if body.dtype.kind not in "iu":
            raise ShardWriterError(f"{doc_id}: token ids must be integers, got dtype {body.dtype}")
        lo, hi = int(body.min()), int(body.max())
        if lo < 0 or hi > UINT16_MAX:
            raise TokenOverflowError(f"{doc_id}: token ids span [{lo}, {hi}], which does not fit uint16")
        if hi >= self.vocab_size:
            raise TokenOverflowError(f"{doc_id}: token id {hi} is outside the tokenizer vocabulary ({self.vocab_size})")
        if lo < NUM_FIXED_SPECIALS:
            bad = np.unique(body[body < NUM_FIXED_SPECIALS])[:8].tolist()
            raise ShardWriterError(f"{doc_id}: body contains special ids {bad} (below {NUM_FIXED_SPECIALS}); bodies "
                                   f"must be literal text, the writer adds the only special ids (file_sep, eos)")
        path = record.get("path")
        pii = record.get("pii_redactions", PII_NOT_RUN)
        if isinstance(pii, bool) or not isinstance(pii, int) or pii < PII_NOT_RUN:
            raise ShardWriterError(f"{doc_id}: pii_redactions must be an integer >= {PII_NOT_RUN} (-1 = the PII gate did "
                                   f"not run on this document), got {pii!r}")
        reserve_key: Optional[str] = None
        if self.sft_reserve_pct > 0:
            reserve_key = extract_reserve_key(record, dataset_id=src["dataset_id"])
        meta = _Meta(doc_id, record["source_id"], record.get("url") if isinstance(record.get("url"), str) else None,
                     record["licence"], self.family, path if self.family == CODE_FAMILY and isinstance(path, str) and path else None, text_sha, pii)
        try:
            dup = self.dedup.seen(doc_id) if self.dedup is not None else False
        except BaseException as exc:
            self._mark_failed(exc)
            raise
        if dup:
            raise ShardWriterError(f"{doc_id}: duplicate document id (reported by the dedup index)")
        if reserve_key is not None and is_sft_reserved(reserve_key, reserve_pct=self.sft_reserve_pct):
            self._n_sft_reserved += 1
            self._sft_reserved_tokens += int(body.size) + 2
            if self._skip == 0 and self._on_sft_reserved is not None:
                self._on_sft_reserved(record, reserve_key)
            return
        try:
            if self.dedup is None:
                self._id_keys.append(int.from_bytes(hashlib.sha256(doc_id.encode("utf-8", "surrogatepass")).digest()[:8], "big"))
            arr = np.concatenate([np.asarray([self.sep], dtype=np.uint16), body.astype(np.uint16),
                                  np.asarray([self.eos], dtype=np.uint16)])  # always a fresh copy
            if self.shuffle_buffer > 1:
                self._buffer.append((arr, meta))
                self._buffer_tokens += int(arr.size)
                while self._buffer and (len(self._buffer) > self.shuffle_buffer or self._buffer_tokens > self.shuffle_buffer_tokens):
                    self._emit(*self._pop_random())
            else:
                self._emit(arr, meta)
        except BaseException as exc:
            self._mark_failed(exc)
            raise

    def _pop_random(self) -> tuple[np.ndarray, _Meta]:
        i = self._rng.randrange(len(self._buffer))
        self._buffer[i], self._buffer[-1] = self._buffer[-1], self._buffer[i]
        arr, meta = self._buffer.pop()
        self._buffer_tokens -= int(arr.size)
        return arr, meta

    # ------------------------------------------------------------------ output
    def _is_val(self, doc_id: str) -> bool:
        h = hashlib.sha256(f"{self.split_seed}|val|{doc_id}".encode("utf-8", "surrogatepass")).digest()
        return int.from_bytes(h[:8], "big") / float(1 << 64) < self.val_frac

    def _emit(self, arr: np.ndarray, m: _Meta) -> None:
        link = f"{m.doc_id}\0{m.text_sha}\n".encode("utf-8", "surrogatepass")
        if self._skip > 0:  # replay of a resumed build: this document is already committed in a finished shard
            self._chain.update(link)
            self._emitted += 1
            self._skip -= 1
            if self._skip == 0 and self._chain.hexdigest() != self._expect_digest:
                raise ShardWriterError("input differs from the interrupted build: the replayed documents are not the "
                                       "ones the finished shards were built from (same order, same texts needed)")
            return
        raw = arr.astype("<u2", copy=False).tobytes()
        n = int(arr.size)
        if self._is_val(m.doc_id):
            if self._val is None:
                self._check_disk("opening the validation file")
                self._val = _Stream(self.staging / "val.bin", "val", segmented=self._resumable)
            self._val.add(raw, n, self._n_val, m)
            self._n_val += 1
        else:
            if self._train is not None and self._train.tokens >= self.shard_tokens:
                self._close_train()
            if self._train is None:
                self._check_disk("opening a train shard")
                self._train = _Stream(self.staging / f"train_{len(self._train_records):03d}.bin", "train")
                self._train_local_starts.append(self._n_train)
            self._train.add(raw, n, self._n_train, m)
            self._n_train += 1
        lic = self._licences.setdefault(m.licence, {"docs": 0, "tokens": 0})
        lic["docs"] += 1
        lic["tokens"] += n
        self._chain.update(link)
        self._emitted += 1

    def _close_train(self, checkpoint: bool = True) -> None:
        assert self._train is not None
        self._train_records.append(self._train.finish())
        self._train = None
        if checkpoint and self._resumable:
            self._write_checkpoint()

    # ------------------------------------------------------------------ lifecycle
    def abort(self) -> None:
        """Discard everything written so far (open or failed writer).  The published family is untouched.  A no-op once
        the build left staging (``renamed``) or was kept there on purpose (``staged``)."""
        if self._state not in ("open", "failed"):
            return
        for s in (self._val, self._train):
            if s is not None:
                s.close_quietly()
        self._val = self._train = None
        self._buffer = []
        shutil.rmtree(self.staging, ignore_errors=True)
        self._state = "aborted"

    def abandon(self) -> None:
        """Release the open files and leave the staging directory exactly as it is (what a crash leaves behind).  For a
        resumable build this keeps the checkpoint for a later writer with the same ``resume_id``.  No-op once the
        build left staging."""
        if self._state not in ("open", "failed"):
            return
        for s in (self._val, self._train):
            if s is not None:
                s.close_quietly()
        self._val = self._train = None
        self._buffer = []
        self._state = "abandoned"

    def __enter__(self) -> "FamilyShardWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._state in ("open", "failed"):
            failure = self._failure if self._state == "failed" else ""
            kept = self._resumable
            self.abandon() if kept else self.abort()
            fate = "the checkpoint was kept for resume" if kept else "the staged data was discarded"
            if exc_type is None:
                if failure:
                    raise ShardWriterError(f"writer failed ({failure}): nothing was published and {fate}")
                raise ShardWriterError(f"writer block exited without close(): nothing was published and {fate}")

    def close(self) -> dict[str, Any]:
        """Finish the generation, verify it in staging, publish it atomically and return the manifest (plus
        ``_generation``).  A failed writer aborts here and raises."""
        if self._state == "failed":
            failure = self._failure
            kept = self._resumable
            self.abandon() if kept else self.abort()
            raise ShardWriterError(f"writer failed earlier ({failure}): nothing was published and "
                                   f"{'the checkpoint was kept for resume' if kept else 'the staged data was discarded'}")
        if self._state != "open":
            raise ShardWriterError(f"writer is {self._state}")
        try:
            manifest, name = self._finalize()
        except BaseException:
            # no-op once the build is kept (staged) or the generation directory exists (renamed)
            self.abandon() if self._resumable else self.abort()
            raise
        self._state = "published"
        return {**manifest, "_generation": name}

    def _finalize(self) -> tuple[dict[str, Any], str]:
        self._check_disk("finishing the build")
        if self.dedup is None:
            keys = np.frombuffer(self._id_keys, dtype=np.uint64)
            if np.unique(keys).size != keys.size:
                raise ShardWriterError("duplicate (or 64-bit-colliding) document ids: deduplicate by doc_id before writing")
        while self._buffer:
            self._emit(*self._pop_random())
        if self._skip > 0:
            raise ShardWriterError(f"replay ended {self._skip} documents before the {self.resumed_docs} already committed "
                                   f"by the interrupted build: the same input must be fed again from the start")
        if self._val is None or self._n_val == 0:
            raise ShardWriterError(f"the split left no validation documents ({self._n_train} train); raise val_frac "
                                   f"or add documents (verify_manifest needs a non-empty validation set)")
        if self._train is None or self._n_train == 0:
            raise ShardWriterError(f"the split left no training documents ({self._n_val} validation); lower val_frac")
        val_rec = self._val.finish()
        self._val_part_files = list(self._val.parts)  # includes the part ``finish`` just wrote
        self._val = None
        self._close_train(checkpoint=False)
        n_val, n_train = self._n_val, self._n_train
        for rec, start in zip(self._train_records, self._train_local_starts):
            rec["doc_range"] = [n_val + start, n_val + start + rec["raw_docs"]]
        train_tokens = sum(r["num_tokens"] for r in self._train_records)
        total_tokens = val_rec["num_tokens"] + train_tokens
        tok = self.tok
        is_code = self.family == CODE_FAMILY
        manifest: dict[str, Any] = {
            "format_version": 2, "schema": SCHEMA, "family": self.family, "dtype": "uint16",
            "dataset": f"orrery-v5/{self.family}", "config": "v5-family", "split": "train", "text_field": "text",
            "document_format": "<|file_sep|>{path}\\n{code}<eos>" if is_code else "<|file_sep|>{text}<eos>",
            "file_sep_encoding": "special-token-id", "file_sep_token_id": self.sep,
            "tokenizer_dir": self._tok_rel,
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
            "shuffle": {"seed": self.seed, "scope": "buffer" if self.shuffle_buffer > 1 else "none",
                        "buffer_docs": self.shuffle_buffer, "buffer_tokens": self.shuffle_buffer_tokens},
            "split_seed": self.split_seed, "val_frac": self.val_frac, "complete": True,
            "sft_reserve": {"pct": self.sft_reserve_pct, "buckets": DEFAULT_RESERVE_BUCKETS,
                            "reserved_docs": self._n_sft_reserved, "reserved_tokens": self._sft_reserved_tokens},
            "doc_meta": {"schema": DOC_META_SCHEMA, "columns": list(DOC_META_COLUMNS), "source_join": "sources[].name"},
            "shards": {"val": val_rec, "train_shards": self._train_records},
        }
        mp = self.staging / "manifest.json"
        with open(mp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        _fsync_dir(self.staging)
        _verify_generation_dir(self.staging, family=self.family)  # publish_generation's checks; a mismatch publishes nothing
        manifest_sha = _file_sha256(mp)
        if self._resumable:
            # Verified. The merged parts are redundant now. resume.json stays until the rename has succeeded, and the
            # marker tells a later writer with this resume_id that the directory is a finished build (publish_staging),
            # not something to resume or wipe.
            # The marker is written and fsynced FIRST: a crash between it and the part deletes still leaves a directory
            # a rerun recognises as a finished build (publish_staging), never one it would resume or wipe.
            (self.staging / STAGED_MARKER).write_text(manifest_sha, encoding="utf-8")
            _fsync_path(self.staging / STAGED_MARKER)
            _fsync_dir(self.staging)
            for name in self._val_part_files:
                _unlink_part(self.staging / name)
        name = self.generation_name or f"gen-{manifest_sha[:16]}"
        gens = self.family_dir / GENERATIONS_DIR
        gens.mkdir(exist_ok=True)
        target = gens / name
        if target.exists():
            self._adopt_existing(target, name, manifest_sha)
        else:
            try:
                _rename_with_retry(self.staging, target)
            except OSError as exc:
                self._state = "staged"  # the finished, verified build stays in staging; abort() must not delete it
                named = f", {name!r}" if self.generation_name is not None else ""
                raise ShardWriterError(
                    f"the build is complete and verified in {self.staging} but could not be renamed to "
                    f"{GENERATIONS_DIR}/{name} ({exc}); finish it later with {self._staging_call(named)} and do not "
                    f"run remove_stale_staging before that") from exc
        self._state = "renamed"  # the generation is complete on disk; abort() must not touch anything now
        _strip_resume_files(target)
        try:
            _fsync_dir(gens)
            _write_pointer(self.family_dir, name, manifest_sha)
        except OSError as exc:
            raise ShardWriterError(
                f"generation {name!r} is complete but CURRENT.json could not be replaced ({exc}); re-point later with "
                f"publish_generation({str(self.family_dir)!r}, {name!r}, family={self.family!r})") from exc
        return manifest, name

    def _staging_call(self, name_arg: str = "") -> str:
        return f"publish_staging({str(self.family_dir)!r}, {self.staging.name!r}{name_arg}, family={self.family!r})"

    def _adopt_existing(self, target: Path, name: str, manifest_sha: str) -> None:
        """``generations/<name>`` already exists.  Reuse it only when the name is digest-derived, its manifest is
        byte-identical to the staged one, and it passes the full verification; then the staged copy is redundant and
        is deleted.  Otherwise keep the finished, verified build in staging (state ``staged``) and raise: CURRENT.json
        is never pointed at a directory that was not verified here."""
        if self.generation_name is not None:
            reason = "generations are immutable and this name was given explicitly"
        else:
            reason = ""
            try:
                if _file_sha256(target / "manifest.json") != manifest_sha:
                    reason = "its manifest.json differs from the staged one"
                else:
                    _verify_generation_dir(target, family=self.family)
            except Exception as exc:  # any failure: the existing directory is not a usable copy of this build
                reason = f"it fails verification ({type(exc).__name__}: {exc})"
        if reason:
            self._state = "staged"
            raise ShardWriterError(
                f"generation {target} already exists and {reason}; nothing was published. The complete, verified build "
                f"is kept in {self.staging}: inspect or remove {target}, then finish with {self._staging_call()} (or "
                f"pass a new name as the third argument); do not run remove_stale_staging before that")
        shutil.rmtree(self.staging)  # byte-identical manifest + verified shards = the same content


# --------------------------------------------------------------------------------------------------------------
# recovery & provenance CLI (Orphans #1 publish_generation, #4 find_documents)
# --------------------------------------------------------------------------------------------------------------
_MAX_QUERY_TERMS = 256
_DEFAULT_MAX_RESULTS = 256
_HARD_MAX_RESULTS = 4096
_MAX_METADATA_JSON_BYTES = 16 * 1024 * 1024
_MAX_RECEIPT_BYTES = 4 * 1024 * 1024
_PUBLISH_LOCK_NAME = ".publish.lock"


def _assert_not_link_or_reparse(path: Path, *, label: str) -> None:
    import stat as _stat

    if not os.path.lexists(path):
        return
    st = os.lstat(path)
    reparse_flag = int(getattr(_stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))
    if _stat.S_ISLNK(st.st_mode) or bool(int(getattr(st, "st_file_attributes", 0) or 0) & reparse_flag):
        raise ShardWriterError(f"refusing symlink/reparse {label}: {path}")


def _assert_no_link_or_reparse_chain(raw_path: Path, *, label: str, allowed_root: str) -> str:
    """Enforce lexical confinement inside ``allowed_root`` before ``os.lstat``, then walk relative ancestors."""
    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise ShardWriterError(f"unsafe NUL byte in {label}: {raw_path!r}")
    root_real = os.path.realpath(allowed_root)
    root_pfx = root_real if root_real.endswith(os.sep) else (root_real + os.sep)
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)
    cand_abs = os.path.abspath(raw_str)
    cand_nc = os.path.normcase(cand_abs)
    if cand_nc != root_nc and not cand_nc.startswith(root_pfx_nc):
        raise ShardWriterError(f"{label} escapes allowed_root {root_real}: {raw_path}")
    _assert_not_link_or_reparse(Path(root_real), label=label)
    rel = os.path.relpath(cand_abs, root_real)
    if rel not in ("", "."):
        cur = root_real
        for part in Path(rel).parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise ShardWriterError(f"{label} contains traversal outside {root_real}: {raw_path}")
            cur = os.path.join(cur, part)
            cur_abs = os.path.abspath(cur)
            if not cur_abs.startswith(root_pfx) or not os.path.normcase(cur_abs).startswith(root_pfx_nc):
                raise ShardWriterError(f"{label} escapes allowed_root {root_real}: {raw_path}")
            _assert_not_link_or_reparse(Path(cur_abs), label=label)
    cand_real = os.path.realpath(cand_abs)
    cand_real_nc = os.path.normcase(cand_real)
    if (cand_real != root_real and not cand_real.startswith(root_pfx)) or (
        cand_real_nc != root_nc and not cand_real_nc.startswith(root_pfx_nc)
    ):
        raise ShardWriterError(f"{label} resolves outside allowed_root {root_real}: {raw_path}")
    return cand_real


def _read_confined_regular_bytes(
    path: Path, *, label: str, allowed_root: Path, max_bytes: int = _MAX_METADATA_JSON_BYTES
) -> bytes:
    """Open regular file without following symlinks/reparse points and read bounded bytes."""
    import stat as _stat

    root_real = os.path.realpath(str(allowed_root))
    root_pfx = root_real if root_real.endswith(os.sep) else (root_real + os.sep)
    root_pfx_nc = os.path.normcase(root_pfx)
    file_real = os.path.realpath(_assert_no_link_or_reparse_chain(path, label=label, allowed_root=root_real))
    if not file_real.startswith(root_pfx) or not os.path.normcase(file_real).startswith(root_pfx_nc):
        raise ShardWriterError(f"{label} escapes allowed_root {root_real}: {path}")
    lstat_st = os.lstat(file_real)
    if not _stat.S_ISREG(lstat_st.st_mode):
        raise ShardWriterError(f"{label} is not a regular file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(file_real, flags)
    try:
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode):
            raise ShardWriterError(f"{label} is not a regular file: {path}")
        if (st.st_dev, st.st_ino) != (lstat_st.st_dev, lstat_st.st_ino):
            raise ShardWriterError(f"{label} changed during open: {path}")
        if int(st.st_size) > max_bytes:
            raise ShardWriterError(f"{label} exceeds {max_bytes} byte cap: {path}")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            data = fh.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ShardWriterError(f"{label} exceeds {max_bytes} byte cap: {path}")
        return data
    finally:
        os.close(fd)


def _resolve_confined_family_dir(family_dir: Path, *, allowed_root: Optional[Path] = None) -> Path:
    root_str = os.path.realpath(str(allowed_root) if allowed_root is not None else str(family_dir))
    root_pfx = root_str if root_str.endswith(os.sep) else (root_str + os.sep)
    root_nc = os.path.normcase(root_str)
    root_pfx_nc = os.path.normcase(root_pfx)
    fam_real_s = _assert_no_link_or_reparse_chain(family_dir, label="family_dir", allowed_root=root_str)
    if (fam_real_s != root_str and not fam_real_s.startswith(root_pfx)) or (
        os.path.normcase(fam_real_s) != root_nc and not os.path.normcase(fam_real_s).startswith(root_pfx_nc)
    ):
        raise ShardWriterError(f"family_dir {family_dir} escapes allowed_root {root_str}")
    fam_real = Path(fam_real_s)
    if not fam_real.is_dir():
        raise ShardWriterError(f"family_dir does not exist or is not a directory: {family_dir}")
    return fam_real


def _resolve_confined_generation(family_dir: Path, gen_dir_or_id: str) -> tuple[str, Path]:
    fam_real = os.path.realpath(str(family_dir))
    gens_root = Path(fam_real) / GENERATIONS_DIR
    gens_real_s = _assert_no_link_or_reparse_chain(gens_root, label="generations directory", allowed_root=fam_real)
    gens_pfx = gens_real_s if gens_real_s.endswith(os.sep) else (gens_real_s + os.sep)
    gens_pfx_nc = os.path.normcase(gens_pfx)
    raw_arg = str(gen_dir_or_id)
    if any(ch in raw_arg for ch in ("/", "\\", os.sep)) or (os.altsep and os.altsep in raw_arg):
        cand = Path(raw_arg)
        cand_real_s = _assert_no_link_or_reparse_chain(cand, label="generation path", allowed_root=gens_real_s)
        if not cand_real_s.startswith(gens_pfx) or not os.path.normcase(cand_real_s).startswith(gens_pfx_nc):
            raise ShardWriterError(f"generation path {gen_dir_or_id!r} escapes {gens_real_s}")
        if os.path.normcase(os.path.dirname(cand_real_s)) != os.path.normcase(gens_real_s):
            raise ShardWriterError(f"generation path {gen_dir_or_id!r} must be a direct child of {gens_real_s}")
        gen_name = _check_generation_name(Path(cand_real_s).name)
        return gen_name, Path(cand_real_s)
    gen_name = _check_generation_name(raw_arg)
    gen_path = Path(gens_real_s) / gen_name
    gen_real_s = _assert_no_link_or_reparse_chain(gen_path, label="generation directory", allowed_root=gens_real_s)
    if not gen_real_s.startswith(gens_pfx) or not os.path.normcase(gen_real_s).startswith(gens_pfx_nc):
        raise ShardWriterError(f"generation {gen_name!r} resolves outside {gens_real_s}")
    if os.path.normcase(os.path.dirname(gen_real_s)) != os.path.normcase(gens_real_s):
        raise ShardWriterError(f"generation {gen_name!r} must be a direct child of {gens_real_s}")
    return gen_name, Path(gen_real_s)


import threading as _threading

_PUBLISH_LOCK_TLS = _threading.local()


def _family_publish_lock(family_dir: Path) -> Any:
    import contextlib
    import stat as _stat

    @contextlib.contextmanager
    def _ctx() -> Iterable[None]:
        fam_real = os.path.realpath(str(family_dir))
        fam_pfx = fam_real if fam_real.endswith(os.sep) else (fam_real + os.sep)
        lock_key = os.path.normcase(fam_real)
        held: set[str] = getattr(_PUBLISH_LOCK_TLS, "held", None)
        if held is None:
            held = set()
            _PUBLISH_LOCK_TLS.held = held
        if lock_key in held:
            yield
            return
        lock_path = Path(fam_real) / _PUBLISH_LOCK_NAME
        lock_real = _assert_no_link_or_reparse_chain(lock_path, label="publish lock", allowed_root=fam_real)
        if not lock_real.startswith(fam_pfx) or not os.path.normcase(lock_real).startswith(os.path.normcase(fam_pfx)):
            raise ShardWriterError(f"publish lock escapes {fam_real}")
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(lock_real, flags, 0o600)
        locked = False
        try:
            lock_st = os.fstat(fd)
            if not _stat.S_ISREG(lock_st.st_mode):
                raise ShardWriterError(f"publish lock is not a regular file: {lock_path}")
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
            held.add(lock_key)
            yield
        finally:
            held.discard(lock_key)
            if locked:
                try:
                    if os.name == "nt":
                        import msvcrt

                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(fd)

    return _ctx()


def _write_bounded_receipt(receipt_out: Optional[Path], receipt: Mapping[str, Any], *, allowed_root: Path) -> None:
    import tempfile as _tempfile

    if receipt_out is None:
        return
    root_real = os.path.realpath(str(allowed_root))
    root_pfx = root_real if root_real.endswith(os.sep) else (root_real + os.sep)
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)
    out_real = os.path.realpath(_assert_no_link_or_reparse_chain(receipt_out, label="receipt output", allowed_root=root_real))
    if (out_real != root_real and not out_real.startswith(root_pfx)) or (
        os.path.normcase(out_real) != root_nc and not os.path.normcase(out_real).startswith(root_pfx_nc)
    ):
        raise ShardWriterError(f"receipt_out {receipt_out} escapes allowed_root {allowed_root}")
    raw_bytes = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if len(raw_bytes) > _MAX_RECEIPT_BYTES:
        raise ShardWriterError(f"receipt payload ({len(raw_bytes)} B) exceeds {_MAX_RECEIPT_BYTES} B cap")
    out_parent_real = os.path.realpath(os.path.dirname(out_real))
    if (out_parent_real != root_real and not out_parent_real.startswith(root_pfx)) or (
        os.path.normcase(out_parent_real) != root_nc and not os.path.normcase(out_parent_real).startswith(root_pfx_nc)
    ):
        raise ShardWriterError(f"receipt_out parent escapes allowed_root {allowed_root}")
    os.makedirs(out_parent_real, exist_ok=True)
    tfd, tmp_name = _tempfile.mkstemp(prefix=".receipt_", suffix=".tmp", dir=out_parent_real)
    tmp_real = os.path.realpath(tmp_name)
    if not tmp_real.startswith(root_pfx) or not os.path.normcase(tmp_real).startswith(root_pfx_nc):
        os.close(tfd)
        raise ShardWriterError(f"temp receipt path escapes allowed_root {allowed_root}")
    try:
        with os.fdopen(tfd, "wb") as fh:
            tfd = -1
            fh.write(raw_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        _replace_with_retry(Path(tmp_real), Path(out_real))
    except BaseException:
        if tfd >= 0:
            os.close(tfd)
        try:
            Path(tmp_real).unlink(missing_ok=True)
        except OSError:
            pass
        raise


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Explicit recovery & provenance lookup CLI for v5 family shard generations."""
    import argparse

    parser = argparse.ArgumentParser(description="Orrery v5 shard generation recovery and provenance lookup CLI.")
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument(
        "--publish-generation",
        type=str,
        default=None,
        help="Explicit recovery: verify and atomically point CURRENT.json at this generation ID or confined path",
    )
    op.add_argument(
        "--find-documents",
        action="store_true",
        help="Read-only provenance lookup across verified doc_meta sidecars inside a confined family generation",
    )
    parser.add_argument("--family-dir", type=Path, required=True, help="Family directory containing generations/ and CURRENT.json")
    parser.add_argument("--family", type=str, required=True, choices=list(FAMILIES), help="Expected dataset family name")
    parser.add_argument("--allowed-root", type=Path, default=None, help="Optional confinement root (defaults to --family-dir)")
    parser.add_argument(
        "--expected-current",
        type=str,
        default=None,
        help="Required with --publish-generation: expected CURRENT.json generation ID, or 'none' if unpublished",
    )
    parser.add_argument(
        "--confirm-publish",
        action="store_true",
        help="Explicit operator confirmation required to update CURRENT.json via --publish-generation",
    )
    parser.add_argument("--generation", type=str, default=None, help="Generation ID for --find-documents (default: CURRENT.json)")
    parser.add_argument("--doc-id", action="append", default=[], help="Document ID to match (repeatable, max 256)")
    parser.add_argument(
        "--license",
        "--licence",
        dest="licences",
        action="append",
        default=[],
        help="Licence/license string to match (repeatable, max 256)",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=_DEFAULT_MAX_RESULTS,
        help=f"Maximum matching rows collected by --find-documents (default {_DEFAULT_MAX_RESULTS}, cap {_HARD_MAX_RESULTS})",
    )
    parser.add_argument(
        "--include-doc-meta",
        action="store_true",
        help="Include full per-row doc_meta in --find-documents output (default outputs counts and shard IDs only)",
    )
    parser.add_argument("--receipt-out", type=Path, default=None, help="Optional JSON receipt path inside --allowed-root")
    args = parser.parse_args(argv)

    root_arg = args.allowed_root if args.allowed_root is not None else args.family_dir
    family_dir = _resolve_confined_family_dir(args.family_dir, allowed_root=root_arg)
    fam_real = os.path.realpath(str(family_dir))
    fam_pfx = fam_real if fam_real.endswith(os.sep) else (fam_real + os.sep)
    fam_pfx_nc = os.path.normcase(fam_pfx)

    if args.publish_generation is not None:
        if not args.confirm_publish:
            raise ShardWriterError("--publish-generation requires explicit --confirm-publish")
        if args.expected_current is None:
            raise ShardWriterError("--publish-generation requires --expected-current <id_or_none>")
        expected_raw = args.expected_current.strip()
        expected_cur: Optional[str] = None if expected_raw.lower() in ("none", "null") else _check_generation_name(expected_raw)
        target_name, target_path = _resolve_confined_generation(family_dir, args.publish_generation)
        target_real = os.path.realpath(str(target_path))
        if not target_real.startswith(fam_pfx) or not os.path.normcase(target_real).startswith(fam_pfx_nc):
            raise ShardWriterError(f"generation {target_name!r} escapes {fam_real}")
        with _family_publish_lock(family_dir):
            ptr_path = Path(fam_real) / POINTER_NAME
            ptr_abs = os.path.realpath(_assert_no_link_or_reparse_chain(ptr_path, label=POINTER_NAME, allowed_root=fam_real))
            if not ptr_abs.startswith(fam_pfx) or not os.path.normcase(ptr_abs).startswith(fam_pfx_nc):
                raise ShardWriterError(f"{POINTER_NAME} escapes {fam_real}")
            if os.path.lexists(ptr_abs):
                ptr_raw = _read_confined_regular_bytes(Path(ptr_abs), label=POINTER_NAME, allowed_root=Path(fam_real))
                try:
                    ptr_data = json.loads(ptr_raw.decode("utf-8"))
                except Exception as exc:
                    raise ShardWriterError(f"malformed {POINTER_NAME}: {exc}") from exc
                if not isinstance(ptr_data, dict):
                    raise ShardWriterError(f"{POINTER_NAME} must be a JSON object")
                actual_raw = ptr_data.get("generation")
                if not isinstance(actual_raw, str) or not actual_raw.strip():
                    raise ShardWriterError(f"{POINTER_NAME} missing valid non-empty string 'generation'")
                actual_cur: Optional[str] = _check_generation_name(actual_raw)
            else:
                actual_cur = None
            if actual_cur != expected_cur:
                raise ShardWriterError(
                    f"stale CURRENT.json: expected {expected_cur!r}, found {actual_cur!r}; refusing publish"
                )
            published_path = publish_generation(family_dir, target_name, family=args.family)
            pub_mp = published_path / "manifest.json"
            manifest_sha = hashlib.sha256(
                _read_confined_regular_bytes(pub_mp, label="manifest.json", allowed_root=Path(fam_real))
            ).hexdigest()
            prior_retained = [g for g in list_generations(family_dir) if g != target_name]
        receipt: dict[str, Any] = {
            "action": "publish_generation",
            "family": args.family,
            "previous_generation": actual_cur,
            "published_generation": target_name,
            "manifest_sha256": manifest_sha,
            "generation_path": str(published_path),
            "retained_prior_generations": prior_retained,
        }
    else:
        if len(args.doc_id) > _MAX_QUERY_TERMS:
            raise ShardWriterError(f"too many --doc-id terms ({len(args.doc_id)} > {_MAX_QUERY_TERMS})")
        if len(args.licences) > _MAX_QUERY_TERMS:
            raise ShardWriterError(f"too many --license terms ({len(args.licences)} > {_MAX_QUERY_TERMS})")
        if isinstance(args.max_results, bool) or not (1 <= int(args.max_results) <= _HARD_MAX_RESULTS):
            raise ShardWriterError(f"--max-results must be in [1, {_HARD_MAX_RESULTS}], got {args.max_results!r}")
        if args.generation is not None:
            gen_name, gen_path = _resolve_confined_generation(family_dir, args.generation)
        else:
            ptr_path = Path(fam_real) / POINTER_NAME
            _assert_no_link_or_reparse_chain(ptr_path, label=POINTER_NAME, allowed_root=fam_real)
            gens_root = Path(fam_real) / GENERATIONS_DIR
            _assert_no_link_or_reparse_chain(gens_root, label="generations directory", allowed_root=fam_real)
            gen_path = current_generation(Path(fam_real))
            gen_name, gen_path = _resolve_confined_generation(Path(fam_real), gen_path.name)
        gen_real = os.path.realpath(str(gen_path))
        if not gen_real.startswith(fam_pfx) or not os.path.normcase(gen_real).startswith(fam_pfx_nc):
            raise ShardWriterError(f"generation {gen_name!r} escapes {fam_real}")
        mp = Path(gen_real) / "manifest.json"
        raw_mp = _read_confined_regular_bytes(mp, label="manifest.json", allowed_root=Path(fam_real))
        manifest_sha = hashlib.sha256(raw_mp).hexdigest()
        try:
            manifest_obj = json.loads(raw_mp.decode("utf-8"))
        except (json.JSONDecodeError, RecursionError, ValueError) as exc:
            raise ShardWriterError(f"malformed manifest.json in {gen_name}: {exc}") from exc
        if not isinstance(manifest_obj, dict) or manifest_obj.get("family") != args.family:
            raise ShardWriterError(
                f"{gen_name}: manifest family {manifest_obj.get('family') if isinstance(manifest_obj, dict) else None!r} is not {args.family!r}"
            )
        cap = int(args.max_results)
        rows = find_documents(
            family_dir,
            ids=args.doc_id or None,
            licences=args.licences or None,
            generation=Path(gen_real),
            max_results=cap + 1,
        )
        truncated = len(rows) > cap
        bounded_rows = rows[:cap]
        owning_shards = sorted({str(r["shard"]) for r in bounded_rows if "shard" in r})
        receipt = {
            "action": "find_documents",
            "family": args.family,
            "generation": gen_name,
            "manifest_sha256": manifest_sha,
            "match_count": len(bounded_rows),
            "truncated": truncated,
            "max_results": cap,
            "owning_shards": owning_shards,
            "doc_meta_included": bool(args.include_doc_meta),
        }
        if args.include_doc_meta:
            receipt["documents"] = bounded_rows

    _write_bounded_receipt(args.receipt_out, receipt, allowed_root=root_arg)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
