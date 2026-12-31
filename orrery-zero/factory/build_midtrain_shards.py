"""Build mid-train / SFT shards with structured protocol ids and a per-token loss-mask sidecar (plan C4-4).

Pretraining shards stay plain (ids < 40 are only ``<eos>`` and ``<|file_sep|>``; decision D1). Structural tool-protocol
ids (4, 5, 16-19 ...) exist only in the shards this module writes, together with a ``train_NNN.lossmask.bin`` sidecar
(one ``uint8`` per token: ``1`` = supervised, ``0`` = context, label ``-100``) and a manifest with
``kind: midtrain-structured`` and the declared ``allowed_special_ids`` (which ``restamp_tokenizer.scan_shard_set``
checks the shards against). ``PinnedShardLoader`` refuses such a set without its loss mask.

A *structured document* is a list of segments ``(text, special_id | None, supervised)``::

    [doc_start_id (context)] seg_1 seg_2 ... [<eos> (supervised)]

* a segment with ``special_id`` is written as that single id (``text`` must be empty); its ``supervised`` flag is its mask;
* any other segment's ``text`` goes through the literal encoder (no special-token matching), so text such as ``<eos>``
  or ``<|im_start|>`` in tool output is data and can never become a control id; every content id must be >= 40;
* ``doc_start_id`` (default ``<|file_sep|>``, 15) is the document delimiter the loader splits on (``bos_id``); the
  manifest records it as ``file_sep_token_id`` and carries ``doc_ranges`` so ``verify_manifest`` and ``resolve_doc_start`` read it;
  ``<eos>`` and the delimiter may not be used as segment ids;
* a document with no supervised token is refused (it would contribute nothing).

Documents are never split across shards. Input for the CLI is JSON lines ``{"segments": [{"text", "special_id",
"supervised"}, ...]}``; the CLI is not run on real data by the lane that wrote it::

    python build_midtrain_shards.py --train-jsonl a.jsonl --val-jsonl b.jsonl --tokenizer-dir <dir> --out-dir <new dir>

Thread affinity: single threaded, no shared state; the output directory must be new or empty.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

KIND = "midtrain-structured"
FORMAT_MARKER = "orrery-midtrain-structured-v1"
NUM_FIXED_SPECIALS = 40
DEFAULT_DOC_START_ID = 15  # <|file_sep|>
DEFAULT_EOS_ID = 2
LOSS_MASK_NAME = "lossmask"


@dataclass(frozen=True)
class Segment:
    """One piece of a structured document: literal ``text`` or a single protocol ``special_id``."""

    text: str = ""
    special_id: int | None = None
    supervised: bool = True


Encoder = Callable[[Sequence[str]], "list[list[int]]"]


def encode_documents(
    docs: Sequence[Sequence[Segment]],
    encode: Encoder,
    *,
    doc_start_id: int = DEFAULT_DOC_START_ID,
    eos_id: int = DEFAULT_EOS_ID,
    vocab_size: int = 65536,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(tokens uint16, mask uint8)`` per document; ``encode`` is the literal (no special matching) batch encoder."""
    if doc_start_id == eos_id:
        raise ValueError("doc_start_id and eos_id must differ")
    for name, value in (("doc_start_id", doc_start_id), ("eos_id", eos_id)):
        if not (0 <= value < NUM_FIXED_SPECIALS):
            raise ValueError(f"{name} must be a fixed special id (0..{NUM_FIXED_SPECIALS - 1}), got {value}")
    texts: list[str] = []
    for d, doc in enumerate(docs):
        for k, seg in enumerate(doc):
            if seg.special_id is not None:
                if seg.text:
                    raise ValueError(f"doc {d} segment {k}: a special_id segment must have empty text")
                if not (0 <= seg.special_id < NUM_FIXED_SPECIALS):
                    raise ValueError(f"doc {d} segment {k}: special_id {seg.special_id} is not a fixed special id")
                if seg.special_id in (doc_start_id, eos_id):
                    raise ValueError(f"doc {d} segment {k}: ids {doc_start_id} and {eos_id} are document framing")
            elif seg.text:
                texts.append(seg.text)
    ids = encode(texts)
    if len(ids) != len(texts):
        raise ValueError("encoder returned a different number of sequences than texts")
    it = iter(ids)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for d, doc in enumerate(docs):
        toks: list[int] = [doc_start_id]
        mask: list[int] = [0]
        for k, seg in enumerate(doc):
            if seg.special_id is not None:
                piece = [int(seg.special_id)]
            elif seg.text:
                piece = [int(t) for t in next(it)]
                if piece and (min(piece) < NUM_FIXED_SPECIALS or max(piece) >= vocab_size):
                    raise ValueError(
                        f"doc {d} segment {k}: content encoded to an id outside [{NUM_FIXED_SPECIALS}, {vocab_size}) "
                        f"(min {min(piece)}, max {max(piece)}); content must never produce control ids"
                    )
            else:
                continue
            toks += piece
            mask += [1 if seg.supervised else 0] * len(piece)
        toks.append(eos_id)
        mask.append(1)
        if not any(mask[1:-1]):
            raise ValueError(f"doc {d} has no supervised token")
        out.append((np.asarray(toks, dtype=np.uint16), np.asarray(mask, dtype=np.uint8)))
    return out


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_group(
    out_dir: Path, stem: str, encoded: Sequence[tuple[np.ndarray, np.ndarray]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    tokens = np.concatenate([t for t, _ in encoded]) if encoded else np.zeros(0, dtype=np.uint16)
    mask = np.concatenate([m for _, m in encoded]) if encoded else np.zeros(0, dtype=np.uint8)
    if tokens.shape[0] != mask.shape[0]:
        raise AssertionError("token and mask lengths diverged")
    if tokens.shape[0] == 0:
        raise ValueError(f"{stem}: no tokens to write")
    tok_name, mask_name = f"{stem}.bin", f"{stem}.{LOSS_MASK_NAME}.bin"
    tokens.astype("<u2").tofile(out_dir / tok_name)
    mask.tofile(out_dir / mask_name)
    shard = {
        "filename": tok_name,
        "num_tokens": int(tokens.shape[0]),
        "num_bytes": int(tokens.shape[0]) * 2,
        "sha256": _sha256_bytes((out_dir / tok_name).read_bytes()),
    }
    side = {
        "filename": mask_name,
        "num_bytes": int(mask.shape[0]),
        "sha256": _sha256_bytes((out_dir / mask_name).read_bytes()),
        "supervised_tokens": int(mask.sum()),
    }
    return shard, side


def build(
    out_dir: str | Path,
    train_docs: Sequence[Sequence[Segment]],
    val_docs: Sequence[Sequence[Segment]],
    encode: Encoder,
    *,
    tokenizer_json_sha256: str,
    tokenizer_dir_rel: str,
    vocab_size: int,
    shard_tokens: int = 100_000_000,
    doc_start_id: int = DEFAULT_DOC_START_ID,
    eos_id: int = DEFAULT_EOS_ID,
) -> dict[str, Any]:
    """Write ``train_NNN.bin`` + ``.lossmask.bin``, ``val.bin`` + mask and ``manifest.json`` into the new ``out_dir``."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; mid-train shards go to a new directory")
    if shard_tokens < 1:
        raise ValueError("shard_tokens must be >= 1")
    train = encode_documents(train_docs, encode, doc_start_id=doc_start_id, eos_id=eos_id, vocab_size=vocab_size)
    val = encode_documents(val_docs, encode, doc_start_id=doc_start_id, eos_id=eos_id, vocab_size=vocab_size)
    if not train or not val:
        raise ValueError("both train and val need at least one document")
    out.mkdir(parents=True, exist_ok=True)

    groups: list[list[tuple[np.ndarray, np.ndarray]]] = [[]]
    size = 0
    for item in train:
        if size and size + item[0].shape[0] > shard_tokens:
            groups.append([])
            size = 0
        groups[-1].append(item)
        size += item[0].shape[0]
    train_records, train_side = [], []
    n_val = len(val)
    doc_cursor = n_val  # document indices: validation [0, n_val), then train shards in order
    for i, grp in enumerate(groups):
        rec, side = _write_group(out, f"train_{i:03d}", grp)
        rec["doc_range"] = [doc_cursor, doc_cursor + len(grp)]
        doc_cursor += len(grp)
        train_records.append(rec)
        train_side.append({"filename": side["filename"], "sha256": side["sha256"], "num_bytes": side["num_bytes"]})
    val_rec, val_side = _write_group(out, "val", val)

    used = {int(t) for tokens, _ in (*train, *val) for t in np.unique(tokens[tokens < NUM_FIXED_SPECIALS])}
    manifest: dict[str, Any] = {
        "format_version": 2,
        "format": FORMAT_MARKER,
        "kind": KIND,
        "dtype": "uint16",
        # The readers (resolve_doc_start, verify_manifest) expect the file_sep family fields: the document opener is
        # recorded as file_sep_token_id and the format starts with the literal ``<|file_sep|>``.
        "document_format": "<|file_sep|>structured: <doc_start> segments <eos>; ids < 40 only where a segment names them",
        "file_sep_token_id": int(doc_start_id),
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, n_val], "train": [n_val, doc_cursor]},
        "eos_token_id": int(eos_id),
        "tokenizer_dir": tokenizer_dir_rel,
        "tokenizer_json_sha256": tokenizer_json_sha256,
        "vocab_size": int(vocab_size),
        "allowed_special_ids": sorted(used | {int(doc_start_id), int(eos_id)}),
        "complete": True,
        "doc_counts": {"train": len(train), "val": len(val)},
        "token_counts": {
            "train": int(sum(r["num_tokens"] for r in train_records)),
            "val": int(val_rec["num_tokens"]),
        },
        "shards": {"val": val_rec, "train_shards": train_records},
        "sidecars": {
            LOSS_MASK_NAME: {
                "dtype": "uint8",
                "semantics": "1 = supervised token, 0 = context token (label -100); one byte per token",
                "fill_inserted": 1,
                "fill_pad": 0,
                "train_shards": train_side,
                "val": {k: val_side[k] for k in ("filename", "sha256", "num_bytes")},
            }
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def refuse_unshardable(row: dict, where: str) -> None:
    """Rows of the compiled_pairs family carry ``meta.split``; anything but ``"train"`` (prototype output) must not reach a shard."""
    meta = row.get("meta") if isinstance(row, dict) else None
    if isinstance(meta, dict) and meta.get("source") == "compiled_pairs" and meta.get("split") != "train":
        raise ValueError(f"{where}: compiled_pairs document with meta.split={meta.get('split')!r} refused (only 'train' may be sharded)")


def _read_jsonl(path: Path) -> list[list[Segment]]:
    docs: list[list[Segment]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                refuse_unshardable(row, f"{path}:{ln}")
                segs = row["segments"]
                docs.append([Segment(str(s.get("text", "")), s.get("special_id"), bool(s.get("supervised", True))) for s in segs])
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"{path}:{ln}: not a structured document ({exc})") from exc
    return docs


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shard-tokens", type=int, default=100_000_000)
    ap.add_argument("--doc-start-id", type=int, default=DEFAULT_DOC_START_ID)
    args = ap.parse_args(list(argv) if argv is not None else None)

    from transformers import PreTrainedTokenizerFast

    from orrery.data_pipeline import compute_tokenizer_sha256, relative_tokenizer_dir
    from orrery.document_prompts import encode_literal_batch

    tok = PreTrainedTokenizerFast.from_pretrained(str(args.tokenizer_dir), local_files_only=True)
    manifest = build(
        args.out_dir,
        _read_jsonl(args.train_jsonl),
        _read_jsonl(args.val_jsonl),
        lambda texts: encode_literal_batch(tok, texts),
        tokenizer_json_sha256=compute_tokenizer_sha256(args.tokenizer_dir),
        tokenizer_dir_rel=relative_tokenizer_dir(args.tokenizer_dir, args.out_dir),
        vocab_size=len(tok),
        shard_tokens=args.shard_tokens,
        doc_start_id=args.doc_start_id,
    )
    print(json.dumps({"token_counts": manifest["token_counts"], "allowed_special_ids": manifest["allowed_special_ids"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
