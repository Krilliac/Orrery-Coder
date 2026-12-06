"""Restamp a frozen tokenizer and its shard directories onto a NEW tokenizer directory (plan C5-T0 / C5-T2 / C5-RA).

The frozen ``tok32k_ml_v2`` carries a ``<bos>`` post-processor, but its shards were built with ``add_special_tokens=False``
and file_sep framing, so no shard ever contains id 1. The restamped tokenizer is the same tokenizer with
``post_processor: null`` (the form ``train_multilang_tokenizer`` builds today), ``document_format`` and
``add_bos_token: false`` in ``tokenizer_config.json``. Token ids do not change, so the ``.bin`` shards are reused
byte for byte (hardlinks, or copies when the volumes differ) under a new ``manifest.json``.

This tool only ever WRITES NEW DIRECTORIES. It refuses an existing destination and never modifies the source
tokenizer or shard directories (hardlinks share data blocks, so shard files are never opened for writing either).

Steps for one invocation (one source tokenizer, one new tokenizer dir, one or more shard dir pairs)::

    python restamp_tokenizer.py --old-tokenizer-dir D:/OrreryData/tok32k_ml_v2 \\
        --new-tokenizer-dir D:/OrreryData/tok32k_ml_v2r1 \\
        --shard-dir D:/OrreryData/pretrain_shards_ml_v4=D:/OrreryData/pretrain_shards_ml_v4r1

1. Tokenizer: the new ``tokenizer.json`` must equal the old one in vocab, merges, pre-tokenizer, normalizer, decoder
   and added tokens, and differ only in the (BOS-only TemplateProcessing -> null) post-processor. Seeded sample
   documents must encode to identical ids (``add_special_tokens=False``, file_sep framing, and
   ``encode_literal_batch``) and the new tokenizer must add no BOS.
2. Shards (C5-T2): every train/val ``.bin`` is hashed and checked against the manifest's sha256 and size, and the
   token ids are counted (``np.bincount``). A pretraining shard set may contain ids < 40 only from {2 (eos), 15
   (file_sep)}; a manifest ``kind: midtrain-structured`` is scanned against its declared ``allowed_special_ids``
   instead. Ids >= the manifest vocab size are refused. The histogram is written as ``token_histogram.npy``.
3. The new directory gets the shard files (linked), a new ``manifest.json`` (``tokenizer_dir`` and
   ``tokenizer_json_sha256`` only changed), ``token_histogram.npy`` and ``restamp.json`` (schema
   ``orrery-tokenizer-restamp-v1``), and is then verified with ``data_pipeline.verify_manifest``.

Resume compatibility: ``tokenizer_config.json`` changes, so ``tokenizer_sidecars_sha256`` (``train_lm``) changes and
checkpoints made on the old tokenizer refuse to resume on the restamped one. Runs on the restamped tokenizer start
fresh; existing old-tokenizer checkpoints stay on the old tokenizer. The text is also written into ``restamp.json``.

Ladder contract (C5-RA, implemented by the ladder lane): ``run_ladder --summarize`` may pair two receipts whose
``data.manifest_sha256`` / ``data.tokenizer_json_sha256`` differ, and then calls :func:`restamp_alias` with the
``restamp.json`` loaded by :func:`load_restamp`; a True result means "equal except as recorded", and the summary prints
``(restamp alias)``. Anything not recorded still refuses.

Thread affinity: single threaded; no shared state.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orrery import formats  # noqa: E402
from orrery.data_pipeline import (  # noqa: E402
    compute_tokenizer_sidecars_sha256,
    manifest_train_shards,
    relative_tokenizer_dir,
    verify_manifest,
)

SCHEMA = "orrery-tokenizer-restamp-v1"
RESTAMP_FILE = "restamp.json"
HISTOGRAM_FILE = "token_histogram.npy"
DOCUMENT_FORMAT = "<|file_sep|>{path}\n{code}<eos>"  # identical to train_multilang_tokenizer's
NUM_FIXED_SPECIALS = formats.NUM_SPECIAL_TOKENS  # 40
PRETRAIN_ALLOWED_LOW_IDS = frozenset({formats.EOS_ID, formats.SPECIAL_TOKEN_IDS[formats.FILE_SEP]})  # {2, 15}
MIDTRAIN_KIND = "midtrain-structured"
KIND_PRETRAIN = "pretrain-shards"
DEFAULT_SAMPLE_DOCS = 10_000
SAMPLE_SEED = 20261206
_CHUNK_TOKENS = 1 << 24  # 16M uint16 tokens (32 MiB) per read
_SKIP_COPY = frozenset({"manifest.json", ".verified_sha256.json", RESTAMP_FILE, HISTOGRAM_FILE})
_COMPARED_SECTIONS = ("model", "pre_tokenizer", "normalizer", "decoder", "added_tokens", "truncation", "padding")

RESUME_NOTE = (
    "The restamped tokenizer changes tokenizer_config.json, so tokenizer_sidecars_sha256 (train_lm) changes and "
    "checkpoints made on the old tokenizer refuse to resume on it. Runs on the restamped tokenizer start fresh; "
    "existing old-tokenizer checkpoints stay on the old tokenizer. Shard bytes, train/val sha256 and token ids are "
    "unchanged; ladder receipts pair across the restamp only through restamp_alias()."
)


class RestampError(ValueError):
    """A restamp precondition, equivalence check or shard id scan failed; nothing is left behind."""


# ---------------------------------------------------------------------------------------------------------------
# hashing / io
# ---------------------------------------------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------------------------
# tokenizer restamp
# ---------------------------------------------------------------------------------------------------------------
def post_processor_is_bos_only(post_processor: Any, bos_token: str = formats.BOS) -> bool:
    """True for the TemplateProcessing ``<bos> $A`` post-processor (also inside a Sequence of only such blocks)."""
    if not isinstance(post_processor, dict):
        return False
    kind = post_processor.get("type")
    if kind == "Sequence":
        subs = post_processor.get("processors") or []
        return bool(subs) and all(post_processor_is_bos_only(sub, bos_token) for sub in subs)
    if kind != "TemplateProcessing":
        return False
    single = post_processor.get("single") or []
    names = [(item.get("SpecialToken") or {}).get("id") for item in single if isinstance(item, dict) and "SpecialToken" in item]
    sequences = [item for item in single if isinstance(item, dict) and "Sequence" in item]
    return names == [bos_token] and len(sequences) == 1 and len(single) == 2


def _json_sections_equal(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    return [key for key in _COMPARED_SECTIONS if old.get(key) != new.get(key)]


def synthetic_sample_docs(count: int, seed: int = SAMPLE_SEED) -> list[tuple[str, str]]:
    """Seeded ``(path, code)`` documents covering ASCII code, unicode, CRLF, tabs, long runs and special-token look-alikes."""
    rng = random.Random(seed)
    words = ["def", "return", "Write-Host", "SELECT", "FROM", "{", "}", "(", ")", ";", "x", "count", "0x1F", "\u00e9\u00e8",
             "\u65e5\u672c\u8a9e", "\U0001F600", "<eos>", "<|im_start|>", "</tool_call>", "<|file_sep|>", "<bos>",
             "    ", "\t", "12345678", "=", "==", "->", "#", "//"]
    docs: list[tuple[str, str]] = []
    for index in range(count):
        newline = rng.choice(["\n", "\r\n"])
        lines = []
        for _ in range(rng.randint(1, 12)):
            lines.append("".join(rng.choice(words) + rng.choice([" ", "", "  "]) for _ in range(rng.randint(1, 10))))
        docs.append((f"src/{rng.choice(['a', 'b', 'c'])}/f{index}.txt", newline.join(lines) + rng.choice(["", newline])))
    return docs


def jsonl_sample_docs(paths: Sequence[Path], count: int) -> list[tuple[str, str]]:
    """The first ``count`` ``(path, text)`` rows across ``paths`` (JSONL with a ``text`` field)."""
    docs: list[tuple[str, str]] = []
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                text = row.get("text")
                if isinstance(text, str) and text:
                    docs.append((str(row.get("path") or f"doc{len(docs)}.txt"), text))
                    if len(docs) >= count:
                        return docs
    return docs


def expand_docs_jsonl(patterns: Sequence[Path | str]) -> list[Path]:
    """Expand each ``--docs-jsonl`` value (a file or a glob such as ``<split>/gen-<id>/heldout/*.jsonl``), sorted per pattern."""
    files: list[Path] = []
    for pattern in patterns:
        text = str(pattern)
        hits = sorted(glob.glob(text)) if glob.has_magic(text) else [text]
        if not hits:
            raise RestampError(f"--docs-jsonl {text!r} matched no files")
        for hit in hits:
            if Path(hit) not in files:
                files.append(Path(hit))
    return files


def describe_sample_source(files: Sequence[Path], jsonl_docs: int, synthetic_docs: int) -> dict[str, Any]:
    """What the equivalence sample was: ``split`` (held-out JSONL rows, with the file list) or ``synthetic`` (seeded)."""
    return {"kind": "split" if jsonl_docs > 0 else "synthetic",
            "files": [Path(f).name for f in files] if jsonl_docs > 0 else [],
            "file_count": len(files) if jsonl_docs > 0 else 0,
            "jsonl_docs": jsonl_docs, "synthetic_docs": synthetic_docs}


def verify_tokenizer_equivalent(old_dir: Path, new_dir: Path, docs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Prove ``new_dir`` is ``old_dir`` minus the BOS post-processor. Raises :class:`RestampError` otherwise."""
    from transformers import PreTrainedTokenizerFast

    from orrery.document_prompts import encode_literal_batch

    old_json = _read_json(Path(old_dir) / "tokenizer.json")
    new_json = _read_json(Path(new_dir) / "tokenizer.json")
    differing = _json_sections_equal(old_json, new_json)
    if differing:
        raise RestampError(f"tokenizer.json differs from the source in {differing} (vocab, merges and pre-tokenizer must be equal)")
    if new_json.get("post_processor") is not None:
        raise RestampError("restamped tokenizer.json must have post_processor null")
    if not docs:
        raise RestampError("no sample documents to compare encodings on")

    old_tok = PreTrainedTokenizerFast.from_pretrained(str(old_dir), local_files_only=True)
    new_tok = PreTrainedTokenizerFast.from_pretrained(str(new_dir), local_files_only=True)
    if new_tok.encode("def f(): pass", add_special_tokens=True) != new_tok.encode("def f(): pass", add_special_tokens=False):
        raise RestampError("restamped tokenizer still adds special tokens (an automatic <bos>)")

    codes = [code for _path, code in docs]
    framed = [formats.build_file_document(path, code) for path, code in docs]
    sep_len = len(formats.FILE_SEP)
    bodies = [text[sep_len:] for text in framed]
    checks = {
        "plain": (old_tok(codes, add_special_tokens=False)["input_ids"], new_tok(codes, add_special_tokens=False)["input_ids"]),
        "file_sep_body": (encode_literal_batch(old_tok, bodies), encode_literal_batch(new_tok, bodies)),
        "literal_batch": (encode_literal_batch(old_tok, codes), encode_literal_batch(new_tok, codes)),
    }
    for name, (old_ids, new_ids) in checks.items():
        if len(old_ids) != len(new_ids) or any(a != b for a, b in zip(old_ids, new_ids)):
            raise RestampError(f"{name}: token ids differ between the source and the restamped tokenizer")
    return {"vocab_merges_equal": True, "sample_docs": len(docs), "ids_identical": True,
            "encodings_checked": sorted(checks)}


def restamp_tokenizer(old_dir: str | Path, new_dir: str | Path, docs: Sequence[tuple[str, str]],
                      sample_source: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write ``new_dir`` (must not exist) from ``old_dir`` and verify it. ``old_dir`` is only read.

    ``sample_source`` (see :func:`describe_sample_source`) is carried into the returned info and every restamp.json.
    """
    from tokenizers import Tokenizer

    old_dir, new_dir = Path(old_dir), Path(new_dir)
    if not (old_dir / "tokenizer.json").is_file():
        raise FileNotFoundError(f"no tokenizer.json in {old_dir}")
    if new_dir.exists():
        raise RestampError(f"{new_dir} exists; a restamp only writes new directories")
    if os.path.realpath(old_dir) == os.path.realpath(new_dir):
        raise RestampError("source and destination tokenizer directories are the same")
    old_json = _read_json(old_dir / "tokenizer.json")
    if not post_processor_is_bos_only(old_json.get("post_processor")):
        raise RestampError("the source tokenizer has no BOS-only post-processor; there is nothing to restamp")

    new_dir.mkdir(parents=True)
    try:
        for entry in sorted(old_dir.iterdir()):
            if entry.is_file() and entry.name != "tokenizer.json":
                shutil.copy2(entry, new_dir / entry.name)
        raw = Tokenizer.from_file(str(old_dir / "tokenizer.json"))
        raw.post_processor = None
        raw.save(str(new_dir / "tokenizer.json"))
        config_path = new_dir / "tokenizer_config.json"
        config = _read_json(config_path) if config_path.is_file() else {}
        config["document_format"] = DOCUMENT_FORMAT
        config["add_bos_token"] = False
        _write_json(config_path, config)
        new_sha = sha256_file(new_dir / "tokenizer.json")
        manifest_path = new_dir / "tokenizer_manifest.json"
        if manifest_path.is_file():
            tok_manifest = _read_json(manifest_path)
            tok_manifest["restamped_from"] = {"tokenizer_name": tok_manifest.get("tokenizer_name"),
                                              "tokenizer_json_sha256": tok_manifest.get("tokenizer_json_sha256")}
            tok_manifest["tokenizer_name"] = new_dir.name
            tok_manifest["tokenizer_json_sha256"] = new_sha
            _write_json(manifest_path, tok_manifest)
        evidence = verify_tokenizer_equivalent(old_dir, new_dir, docs)
    except BaseException:
        shutil.rmtree(new_dir, ignore_errors=True)  # only the directory this call created
        raise
    return {
        "old_tokenizer_json_sha256": sha256_file(old_dir / "tokenizer.json"),
        "new_tokenizer_json_sha256": new_sha,
        "old_tokenizer_sidecars_sha256": compute_tokenizer_sidecars_sha256(old_dir),
        "new_tokenizer_sidecars_sha256": compute_tokenizer_sidecars_sha256(new_dir),
        **evidence,
        "sample_source": sample_source,
    }


# ---------------------------------------------------------------------------------------------------------------
# shard scan (C5-T2)
# ---------------------------------------------------------------------------------------------------------------
def hash_and_count(path: Path) -> tuple[str, np.ndarray, int]:
    """One pass over a uint16 shard: (sha256, bincount over 0..65535, token count)."""
    size = path.stat().st_size
    if size % 2:
        raise RestampError(f"{path.name}: {size} bytes is not a whole number of uint16 tokens")
    digest = hashlib.sha256()
    hist = np.zeros(65536, dtype=np.int64)
    with path.open("rb") as handle:
        while True:
            raw = handle.read(_CHUNK_TOKENS * 2)
            if not raw:
                break
            digest.update(raw)
            hist += np.bincount(np.frombuffer(raw, dtype="<u2"), minlength=65536)
    return digest.hexdigest(), hist, size // 2


def check_special_ids(hist: np.ndarray, *, vocab_size: int, allowed_low_ids: Iterable[int]) -> dict[str, Any]:
    """Refuse ids >= ``vocab_size`` and ids < 40 outside ``allowed_low_ids``; return the low-id counts."""
    allowed = set(int(i) for i in allowed_low_ids)
    over = np.nonzero(hist[vocab_size:])[0]
    if over.size:
        ids = (over[:8] + vocab_size).tolist()
        raise RestampError(f"token ids >= vocab size {vocab_size} present (e.g. {ids})")
    low = {int(i): int(hist[i]) for i in range(NUM_FIXED_SPECIALS) if hist[i]}
    stray = {i: c for i, c in low.items() if i not in allowed}
    if stray:
        raise RestampError(f"ids below {NUM_FIXED_SPECIALS} outside the allowed set {sorted(allowed)}: {stray}")
    return {"low_id_counts": low, "allowed_low_ids": sorted(allowed)}


def declared_allowed_ids(manifest: dict[str, Any]) -> tuple[str, frozenset[int]]:
    """``(kind, allowed low ids)`` for a shard manifest: pretraining sets allow {2, 15}; mid-train ones declare theirs."""
    kind = manifest.get("kind")
    if kind == MIDTRAIN_KIND:
        declared = manifest.get("allowed_special_ids")
        if not (isinstance(declared, list) and declared and all(isinstance(i, int) and 0 <= i < NUM_FIXED_SPECIALS for i in declared)):
            raise RestampError("a midtrain-structured manifest must declare allowed_special_ids (ints in 0..39)")
        return MIDTRAIN_KIND, frozenset(declared)
    if kind not in (None, KIND_PRETRAIN):
        raise RestampError(f"unknown shard manifest kind {kind!r}")
    return KIND_PRETRAIN, PRETRAIN_ALLOWED_LOW_IDS


def scan_shard_set(shard_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Hash every train/val shard against the manifest, count ids, enforce the id set. Reads only."""
    kind, allowed = declared_allowed_ids(manifest)
    infos = [("val", manifest["shards"]["val"])] + [("train", i) for i in manifest_train_shards(manifest)]
    hist = np.zeros(65536, dtype=np.int64)
    for role, info in infos:
        path = shard_dir / info["filename"]
        if not path.is_file():
            raise FileNotFoundError(f"shard missing: {path}")
        digest, counts, tokens = hash_and_count(path)
        if digest != info.get("sha256"):
            raise RestampError(f"{info['filename']}: sha256 does not match the manifest")
        if "num_bytes" in info and path.stat().st_size != info["num_bytes"]:
            raise RestampError(f"{info['filename']}: size does not match the manifest")
        if "num_tokens" in info and tokens != info["num_tokens"]:
            raise RestampError(f"{info['filename']}: token count does not match the manifest")
        hist += counts
    vocab_size = int(manifest.get("vocab_size") or 65536)
    report = check_special_ids(hist, vocab_size=vocab_size, allowed_low_ids=allowed)
    return {"kind": kind, "histogram": hist[:vocab_size].copy(), "total_tokens": int(hist.sum()), **report}


# ---------------------------------------------------------------------------------------------------------------
# shard directory restamp
# ---------------------------------------------------------------------------------------------------------------
def _link_or_copy(src: Path, dst: Path) -> str:
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        if sha256_file(src) != sha256_file(dst):
            raise RestampError(f"copy of {src.name} does not match its source")
        return "copy"


def restamp_shard_dir(
    src_dir: str | Path, dst_dir: str | Path, *, old_tokenizer_dir: str | Path, new_tokenizer_dir: str | Path,
    tokenizer_info: dict[str, Any], verify: bool = True,
) -> dict[str, Any]:
    """Create ``dst_dir`` (must not exist) as the shard set of ``src_dir`` restamped onto ``new_tokenizer_dir``."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    old_tokenizer_dir, new_tokenizer_dir = Path(old_tokenizer_dir), Path(new_tokenizer_dir)
    if dst_dir.exists():
        raise RestampError(f"{dst_dir} exists; a restamp only writes new directories")
    if os.path.realpath(src_dir) == os.path.realpath(dst_dir):
        raise RestampError("source and destination shard directories are the same")
    manifest_path = src_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("complete") is False:
        raise RestampError(f"{manifest_path} is an incomplete prep")
    old_sha = sha256_file(old_tokenizer_dir / "tokenizer.json")
    if manifest.get("tokenizer_json_sha256") != old_sha:
        raise RestampError("the shard manifest was not built with the source tokenizer (tokenizer_json_sha256 differs)")
    scan = scan_shard_set(src_dir, manifest)  # reads and hashes everything before anything is written

    infos = [manifest["shards"]["val"], *manifest_train_shards(manifest)]
    shard_names = {info["filename"] for info in infos}
    dst_dir.mkdir(parents=True)
    try:
        modes: dict[str, int] = {"hardlink": 0, "copy": 0}
        for entry in sorted(src_dir.iterdir()):
            if entry.is_file() and entry.name not in _SKIP_COPY:
                modes[_link_or_copy(entry, dst_dir / entry.name)] += 1
        missing = shard_names - {p.name for p in dst_dir.iterdir()}
        if missing:
            raise RestampError(f"shards not carried over: {sorted(missing)[:3]}")
        new_manifest = dict(manifest)
        new_manifest["tokenizer_dir"] = relative_tokenizer_dir(new_tokenizer_dir, dst_dir)
        new_manifest["tokenizer_json_sha256"] = tokenizer_info["new_tokenizer_json_sha256"]
        _write_json(dst_dir / "manifest.json", new_manifest)
        np.save(dst_dir / HISTOGRAM_FILE, scan["histogram"])
        record = {
            "schema": SCHEMA,
            "kind": scan["kind"],
            "source_shard_dir": src_dir.name,
            "old_tokenizer_dir": old_tokenizer_dir.name,
            "new_tokenizer_dir": new_tokenizer_dir.name,
            "old_tokenizer_json_sha256": tokenizer_info["old_tokenizer_json_sha256"],
            "new_tokenizer_json_sha256": tokenizer_info["new_tokenizer_json_sha256"],
            "old_tokenizer_sidecars_sha256": tokenizer_info["old_tokenizer_sidecars_sha256"],
            "new_tokenizer_sidecars_sha256": tokenizer_info["new_tokenizer_sidecars_sha256"],
            "old_manifest_sha256": sha256_file(manifest_path),
            "new_manifest_sha256": sha256_file(dst_dir / "manifest.json"),
            "vocab_merges_equal": tokenizer_info["vocab_merges_equal"],
            "sample_docs": tokenizer_info["sample_docs"],
            "sample_source": tokenizer_info.get("sample_source"),
            "ids_identical": tokenizer_info["ids_identical"],
            "train_sha256": [str(i["sha256"]) for i in manifest_train_shards(manifest)],
            "val_sha256": str(manifest["shards"]["val"]["sha256"]),
            "train_sha256_unchanged": True,
            "val_sha256_unchanged": True,
            "shard_files": modes,
            "id_scan": {"total_tokens": scan["total_tokens"], "allowed_low_ids": scan["allowed_low_ids"],
                        "low_id_counts": {str(k): v for k, v in scan["low_id_counts"].items()},
                        "histogram_file": HISTOGRAM_FILE},
            "resume_note": RESUME_NOTE,
        }
        _write_json(dst_dir / RESTAMP_FILE, record)
        if verify:
            verify_manifest(dst_dir, tokenizer_dir=new_tokenizer_dir)
    except BaseException:
        shutil.rmtree(dst_dir, ignore_errors=True)  # only the directory this call created; hardlinks leave the source intact
        raise
    return record


# ---------------------------------------------------------------------------------------------------------------
# reader / alias contract (C5-RA)
# ---------------------------------------------------------------------------------------------------------------
_REQUIRED_KEYS = ("old_tokenizer_json_sha256", "new_tokenizer_json_sha256", "old_manifest_sha256", "new_manifest_sha256",
                  "train_sha256", "val_sha256")


def load_restamp(path: str | Path) -> dict[str, Any]:
    """Read and validate a ``restamp.json`` (a file path or the directory holding it)."""
    p = Path(path)
    p = p / RESTAMP_FILE if p.is_dir() else p
    record = _read_json(p)
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise RestampError(f"{p}: not a {SCHEMA} record")
    absent = [key for key in _REQUIRED_KEYS if key not in record]
    if absent:
        raise RestampError(f"{p}: missing {absent}")
    if not (record.get("vocab_merges_equal") is True and record.get("ids_identical") is True
            and record.get("train_sha256_unchanged") is True and record.get("val_sha256_unchanged") is True):
        raise RestampError(f"{p}: the record does not assert an identity-preserving restamp")
    return record


def restamp_alias(restamp: dict[str, Any], data_a: dict[str, Any], data_b: dict[str, Any]) -> bool:
    """True iff two receipt ``data`` blocks differ in manifest/tokenizer sha exactly as ``restamp`` records.

    One must carry the old (manifest, tokenizer) pair and the other the new pair, and both must carry the recorded
    train shard list and val sha256. Equal fingerprints return False (no alias is needed); any other difference
    (an unrecorded sha, a different shard list) returns False, so the caller still refuses.
    """
    old = (restamp["old_manifest_sha256"], restamp["old_tokenizer_json_sha256"])
    new = (restamp["new_manifest_sha256"], restamp["new_tokenizer_json_sha256"])

    def pair(data: dict[str, Any]) -> tuple[Any, Any]:
        return data.get("manifest_sha256"), data.get("tokenizer_json_sha256")

    if {pair(data_a), pair(data_b)} != {old, new}:
        return False
    for data in (data_a, data_b):
        if data.get("train_sha256") != restamp["train_sha256"] or data.get("val_sha256") != restamp["val_sha256"]:
            return False
    return True


# ---------------------------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------------------------
def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--old-tokenizer-dir", type=Path, required=True)
    parser.add_argument("--new-tokenizer-dir", type=Path, required=True)
    parser.add_argument("--shard-dir", action="append", default=[], metavar="SRC=DST",
                        help="source shard dir and the NEW dir to create (repeatable)")
    parser.add_argument("--sample-docs", type=int, default=DEFAULT_SAMPLE_DOCS)
    parser.add_argument("--docs-jsonl", type=Path, action="append", default=[],
                        help="JSONL held-out file or glob (text field) to compare encodings on, e.g. <split_ml_v4>/gen-<id>/heldout/*.jsonl; "
                             "repeatable; synthetic seeded docs fill the rest. restamp.json records split vs synthetic")
    parser.add_argument("--no-verify", action="store_true", help="skip the final verify_manifest re-hash of each new shard dir")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    pairs = []
    for item in args.shard_dir:
        src, sep, dst = item.partition("=")
        if not sep or not src or not dst:
            raise SystemExit(f"--shard-dir expects SRC=DST, got {item!r}")
        pairs.append((Path(src), Path(dst)))
    for _src, dst in pairs:
        if dst.exists():
            raise SystemExit(f"{dst} exists; a restamp only writes new directories")
    files = expand_docs_jsonl(args.docs_jsonl)
    docs = jsonl_sample_docs(files, args.sample_docs)
    jsonl_docs = len(docs)
    docs += synthetic_sample_docs(max(0, args.sample_docs - len(docs)))
    source = describe_sample_source(files, jsonl_docs, len(docs) - jsonl_docs)
    info = restamp_tokenizer(args.old_tokenizer_dir, args.new_tokenizer_dir, docs, sample_source=source)
    print(f"[restamp] tokenizer {args.new_tokenizer_dir} sha256 {info['new_tokenizer_json_sha256']}", file=sys.stderr)
    written: list[Path] = []
    try:
        for src, dst in pairs:
            record = restamp_shard_dir(src, dst, old_tokenizer_dir=args.old_tokenizer_dir,
                                       new_tokenizer_dir=args.new_tokenizer_dir, tokenizer_info=info,
                                       verify=not args.no_verify)
            written.append(dst)
            print(f"[restamp] {dst} manifest sha256 {record['new_manifest_sha256']} "
                  f"ids<40 {record['id_scan']['low_id_counts']}", file=sys.stderr)
    except BaseException:
        # Leave no half restamp: remove only the directories this invocation created.
        for dst in written:
            shutil.rmtree(dst, ignore_errors=True)
        shutil.rmtree(args.new_tokenizer_dir, ignore_errors=True)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
