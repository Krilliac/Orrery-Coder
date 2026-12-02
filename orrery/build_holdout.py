"""Build the reference-model training set: the tokenizer's own row groups, tokenized like train data.

The corpus manifest (``row_group_split``) holds three disjoint sets of whole parquet row groups: the ones the
tokenizer was trained on, validation, and train (everything else). The tokenizer row groups are never trained
on by the main run, so they are a clean holdout for a small *reference* model (RHO-LOSS style reducible loss:
NLL of the learner minus NLL of a reference trained only on data the learner never saw).

This tool writes those row groups as a data directory ``train_lm.py --data-dir`` accepts unchanged:

* ``train_000.bin ...``: documents encoded exactly like ``prepare_shards`` train documents (the same
  ``_iter_encoded_docs`` / ``encode_literal_batch`` path, ``<bos> ids <eos>`` as little-endian uint16, empty
  documents dropped), shuffled inside each shard with the same ``(seed, shard index)`` rule;
* ``val.bin``: a byte copy of the corpus ``val.bin`` (its SHA-256 is checked against the source manifest), so the
  reference model's validation loss is on the same tokens as the main run's;
* ``manifest.json``: passes ``verify_manifest``. ``row_group_split.val`` is the corpus validation set,
  ``row_group_split.tokenizer`` is empty and ``excluded_from_train`` equals ``val`` (the verifier's rules);
  ``row_group_split.train_row_groups`` and ``holdout`` record that train here = the tokenizer holdout;
* ``holdout_docs.parquet``: one row per written document, with where its tokens are.

The output is deterministic: no timestamps, fixed iteration order, fixed shuffle seed.

Thread affinity: single-threaded (the tokenizer backend is mutated while encoding).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import PreTrainedTokenizerFast  # noqa: E402

from orrery.data_pipeline import (  # noqa: E402
    MANIFEST_FORMAT_VERSION_SHARDED,
    UINT16_MAX,
    _atomic_write_json,
    _fsync_file,
    _iter_encoded_docs,
    _pack_to_uint16_bytes,
    compute_file_sha256,
    compute_tokenizer_sha256,
    describe_data_files,
    list_parquet_row_groups,
    load_manifest,
    load_tokenizer_build_record,
    resolve_data_files,
    verify_manifest,
)

DEFAULT_SHARD_TOKENS = 100_000_000
DEFAULT_SHUFFLE_SEED = 1337
META_COLUMNS = ("id", "url", "score", "int_score", "language_score")
HOLDOUT_DOCS_NAME = "holdout_docs.parquet"


def _pairs(value: Any, what: str) -> list[tuple[int, int]]:
    try:
        return [(int(f), int(g)) for f, g in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {what} in manifest: {type(exc).__name__}: {exc}") from exc


def source_row_group_sets(
    manifest: dict[str, Any], files: Sequence[str | Path]
) -> dict[str, set[tuple[int, int]]]:
    """``{"tokenizer", "val", "train", "known"}`` row-group sets of the source corpus.

    ``train`` is every non-empty row group of ``files`` that is not in ``excluded_from_train`` (the manifest's
    own definition of train). Raises if the manifest has no ``row_group_split`` or names groups ``files`` lack.
    """
    split = manifest.get("row_group_split")
    if not isinstance(split, dict):
        raise ValueError("The manifest has no row_group_split: only a local-parquet prep has row-group sets.")
    known = {(f, g) for f, g, rows in list_parquet_row_groups(files) if rows > 0}
    tok = set(_pairs(split["tokenizer"], "row_group_split.tokenizer"))
    val = set(_pairs(split["val"], "row_group_split.val"))
    excluded = set(_pairs(split["excluded_from_train"], "row_group_split.excluded_from_train"))
    missing = sorted((tok | val | excluded) - known)
    if missing:
        raise ValueError(f"row_group_split names row groups these parquet files do not have: {missing[:5]}")
    return {"tokenizer": tok, "val": val, "train": known - excluded, "known": known}


def holdout_row_groups(
    manifest: dict[str, Any], tokenizer_dir: str | Path, files: Sequence[str | Path]
) -> list[tuple[int, int]]:
    """The tokenizer's row groups, sorted (file order), after every cross-check.

    Fails loudly if the manifest's tokenizer list differs from ``tokenizer_build.json`` ``row_groups``, if the
    list is empty, or if any of the groups is also a val group or a train group.
    """
    sets = source_row_group_sets(manifest, files)
    build = load_tokenizer_build_record(tokenizer_dir)
    if build is None or not isinstance(build.get("row_groups"), list):
        raise ValueError(f"{tokenizer_dir} has no tokenizer_build.json with row_groups; cannot cross-check the holdout.")
    build_groups = set(_pairs(build["row_groups"], "tokenizer_build.json row_groups"))
    tok = sets["tokenizer"]
    if build_groups != tok:
        raise ValueError(
            f"Manifest row_group_split.tokenizer ({len(tok)} groups) differs from tokenizer_build.json row_groups "
            f"({len(build_groups)} groups); only in manifest: {sorted(tok - build_groups)[:5]}, "
            f"only in build record: {sorted(build_groups - tok)[:5]}."
        )
    if not tok:
        raise ValueError("The tokenizer row-group set is empty; there is no holdout.")
    in_val = sorted(tok & sets["val"])
    in_train = sorted(tok & sets["train"])
    if in_val or in_train:
        raise ValueError(
            f"Holdout row groups overlap the corpus: {len(in_val)} in val {in_val[:5]}, "
            f"{len(in_train)} in train {in_train[:5]}. Refusing to build a contaminated holdout."
        )
    return sorted(tok)


def read_row_group_with_meta(parquet_file: Any, group: int, text_field: str = "text") -> dict[str, list[Any]]:
    """One row group as column lists: ``text`` plus ``META_COLUMNS`` (a missing metadata column becomes None)."""
    names = parquet_file.schema_arrow.names
    if text_field not in names:
        raise ValueError(f"parquet file has no column {text_field!r} (columns: {names})")
    wanted = [text_field] + [c for c in META_COLUMNS if c in names]
    table = parquet_file.read_row_group(group, columns=wanted)
    out = {c: table.column(c).to_pylist() for c in wanted}
    n = table.num_rows
    for c in META_COLUMNS:
        out.setdefault(c, [None] * n)
    out["text"] = [t if isinstance(t, str) else "" for t in out.pop(text_field)]
    return out


def encode_row_group(
    tokenizer: PreTrainedTokenizerFast, texts: Sequence[str], batch_size: int = 512
) -> list[list[int] | None]:
    """Token ids per text exactly as ``prepare_shards`` gets them (``None`` for an empty document).

    Goes through ``_iter_encoded_docs`` itself, so literal-special-token handling and the empty-document rule
    cannot drift from the training data.
    """
    rows = iter({"text": t} for t in texts)
    encoded = list(_iter_encoded_docs(rows, 0, tokenizer, "text", lambda: batch_size))
    assert [i for i, _ in encoded] == list(range(len(texts)))
    return [ids for _, ids in encoded]


def _write_docs_parquet(path: Path, columns: dict[str, list[Any]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
        [
            ("file_index", pa.int32()),
            ("row_group", pa.int32()),
            ("row_in_group", pa.int32()),
            ("id", pa.string()),
            ("url", pa.string()),
            ("score", pa.float64()),
            ("int_score", pa.int64()),
            ("language_score", pa.float64()),
            ("n_tokens", pa.int32()),
            ("shard", pa.string()),
            ("token_offset", pa.int64()),
        ]
    )
    table = pa.table({name: columns[name] for name in schema.names}, schema=schema)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def build_holdout(
    manifest_path: str | Path,
    data_files: str | Path | Sequence[str | Path],
    tokenizer_dir: str | Path,
    out_dir: str | Path,
    *,
    shard_tokens: int = DEFAULT_SHARD_TOKENS,
    shuffle_seed: int = DEFAULT_SHUFFLE_SEED,
    max_row_groups: int | None = None,
    batch_encode_size: int = 512,
) -> dict[str, Any]:
    """Write the holdout data directory and return its manifest. See the module docstring for the layout.

    ``max_row_groups`` keeps only the first N holdout groups (a smoke run); the manifest records it.
    Ownership: creates files under ``out_dir`` (existing shard files of the same names are replaced).
    """
    import pyarrow.parquet as pq

    if shard_tokens < 1 or shuffle_seed < 0 or (max_row_groups is not None and max_row_groups < 1):
        raise ValueError(f"Invalid arguments: shard_tokens={shard_tokens}, shuffle_seed={shuffle_seed}, max_row_groups={max_row_groups}")
    src_manifest_path = Path(manifest_path)
    if src_manifest_path.is_dir():
        src_manifest_path = src_manifest_path / "manifest.json"
    src = load_manifest(src_manifest_path)
    files = resolve_data_files(data_files)
    tok_dir = Path(tokenizer_dir)

    recorded = [(f["name"], int(f["num_bytes"]), int(f["num_rows"])) for f in src.get("data_files", [])]
    actual = [(f["name"], f["num_bytes"], f["num_rows"]) for f in describe_data_files(files)]
    if recorded != actual:
        raise ValueError("The parquet files do not match the manifest's data_files (names, sizes, row counts).")
    tok_sha = compute_tokenizer_sha256(tok_dir)
    if tok_sha != src.get("tokenizer_json_sha256"):
        raise ValueError(f"Tokenizer SHA-256 {tok_sha} does not match the manifest's {src.get('tokenizer_json_sha256')}.")

    groups = holdout_row_groups(src, tok_dir, files)
    all_holdout_count = len(groups)
    if max_row_groups is not None:
        groups = groups[:max_row_groups]

    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
    vocab_size = len(tokenizer)
    if vocab_size > UINT16_MAX + 1 or vocab_size != int(src["vocab_size"]):
        raise ValueError(f"Tokenizer vocab {vocab_size} does not match the manifest's {src['vocab_size']} (or exceeds uint16).")
    bos_id, eos_id = tokenizer.bos_token_id, tokenizer.eos_token_id
    if bos_id is None or eos_id is None or bos_id != src["bos_token_id"] or eos_id != src["eos_token_id"]:
        raise ValueError("Tokenizer bos/eos ids do not match the manifest.")

    src_val = src["shards"]["val"]
    src_val_path = src_manifest_path.parent / src_val["filename"]
    if not src_val_path.is_file() or compute_file_sha256(src_val_path) != src_val["sha256"]:
        raise ValueError(f"Source validation shard {src_val_path} is missing or does not match the manifest SHA-256.")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    shard_records: list[dict[str, Any]] = []
    doc_cols: dict[str, list[Any]] = {
        k: []
        for k in (
            "file_index", "row_group", "row_in_group", "id", "url", "score", "int_score",
            "language_score", "n_tokens", "shard", "token_offset",
        )
    }
    pending: list[tuple[bytes, int]] = []  # (packed document, index into doc_cols) of the open shard
    shard_written = 0
    shard_first_doc: int | None = None
    shard_end_doc = 0
    shard_raw_docs = 0
    raw_doc_index = 0
    total_tokens = 0
    empty_docs = 0

    def flush_shard() -> None:
        nonlocal pending, shard_written, shard_first_doc, shard_end_doc, shard_raw_docs, total_tokens
        if not pending:
            return
        idx = len(shard_records)
        filename = f"train_{idx:03d}.bin"
        tmp = out / (filename + ".tmp")
        order = np.random.default_rng([int(shuffle_seed), idx]).permutation(len(pending)).tolist()
        hasher = hashlib.sha256()
        offset = 0
        with tmp.open("wb") as f:
            for j in order:
                raw, col_index = pending[j]
                f.write(raw)
                hasher.update(raw)
                doc_cols["shard"][col_index] = filename
                doc_cols["token_offset"][col_index] = offset
                offset += len(raw) // 2
            _fsync_file(f)
        assert offset == shard_written
        os.replace(tmp, out / filename)
        shard_records.append(
            {
                "filename": filename,
                "num_tokens": shard_written,
                "num_bytes": shard_written * 2,
                "sha256": hasher.hexdigest(),
                "doc_range": [shard_first_doc, shard_end_doc],
                "raw_docs": shard_raw_docs,
                "nonempty_docs": len(pending),
            }
        )
        total_tokens += shard_written
        pending = []
        shard_written = 0
        shard_first_doc = None
        shard_raw_docs = 0

    open_file_index: int | None = None
    parquet_file: Any = None
    try:
        for file_index, group in groups:
            if file_index != open_file_index:
                if parquet_file is not None:
                    parquet_file.close()
                parquet_file = pq.ParquetFile(str(files[file_index]))
                open_file_index = file_index
            cols = read_row_group_with_meta(parquet_file, group, src.get("text_field", "text"))
            encoded: list[list[int] | None] = []
            for start in range(0, len(cols["text"]), batch_encode_size):
                encoded.extend(encode_row_group(tokenizer, cols["text"][start : start + batch_encode_size], batch_encode_size))
            for row, ids in enumerate(encoded):
                if shard_first_doc is None:
                    shard_first_doc = raw_doc_index
                shard_raw_docs += 1
                raw_doc_index += 1
                shard_end_doc = raw_doc_index
                if not ids:
                    empty_docs += 1
                    continue
                raw = _pack_to_uint16_bytes([bos_id, *ids, eos_id])
                col_index = len(doc_cols["id"])
                doc_cols["file_index"].append(file_index)
                doc_cols["row_group"].append(group)
                doc_cols["row_in_group"].append(row)
                for c in META_COLUMNS:
                    doc_cols[c].append(cols[c][row])
                doc_cols["n_tokens"].append(len(ids) + 2)
                doc_cols["shard"].append(None)
                doc_cols["token_offset"].append(None)
                pending.append((raw, col_index))
                shard_written += len(ids) + 2
                if shard_written >= shard_tokens:
                    flush_shard()
        flush_shard()
    finally:
        if parquet_file is not None:
            parquet_file.close()
    if not shard_records:
        raise ValueError("The holdout row groups held no non-empty documents.")

    shutil.copyfile(src_val_path, out / "val.bin")
    _write_docs_parquet(out / HOLDOUT_DOCS_NAME, doc_cols)

    train_end = int(shard_records[-1]["doc_range"][1])  # trailing empty documents belong to no shard
    manifest = copy.deepcopy(src)
    for key in ("created_utc", "elapsed_seconds", "finalized"):
        manifest.pop(key, None)
    split = copy.deepcopy(src["row_group_split"])
    val_groups = [list(g) for g in split["val"]]
    manifest["format_version"] = MANIFEST_FORMAT_VERSION_SHARDED
    manifest["tokenizer_dir"] = str(tok_dir.resolve())
    manifest["tokenizer_sample"] = {
        "layout": "row_groups",
        "row_groups": all_holdout_count,
        "disjoint_from_val_and_train": True,
        "row_groups_source": "tokenizer_build.json row_groups",
        "note": "train data of this directory IS the tokenizer sample (reference-model holdout); it is disjoint from the corpus val and train sets",
    }
    manifest["doc_ranges"] = {
        "tokenizer_skip": None,
        "val": None,
        "train": [0, train_end],
        "index_space": "rows of the holdout row groups (row_group_split.train_row_groups) in the listed order",
    }
    manifest["doc_counts"] = {
        "tokenizer_skip": None,
        "val_raw_docs": src["doc_counts"]["val_raw_docs"],
        "val_nonempty_docs": src["doc_counts"]["val_nonempty_docs"],
        "train_raw_docs": train_end,
        "train_nonempty_docs": len(doc_cols["id"]),
    }
    manifest["token_counts"] = {"val": src["token_counts"]["val"], "train": total_tokens}
    manifest["target_train_tokens"] = total_tokens
    manifest["shuffle"] = {"seed": int(shuffle_seed), "scope": "within_shard"}
    manifest["shard_tokens"] = int(shard_tokens)
    manifest["complete"] = True
    manifest["shards"] = {
        "val": {
            "filename": "val.bin",
            "num_tokens": src_val["num_tokens"],
            "num_bytes": src_val["num_bytes"],
            "sha256": src_val["sha256"],
        },
        "train_shards": shard_records,
    }
    split.update(
        tokenizer=[],
        tokenizer_source="none: the tokenizer row groups are this directory's train data (see train_row_groups)",
        val=val_groups,
        excluded_from_train=val_groups,
        train="all rows of the row groups in train_row_groups, in the listed order",
        train_row_groups=[list(g) for g in groups],
        disjoint=True,
    )
    manifest["row_group_split"] = split
    manifest["holdout"] = {
        "kind": "tokenizer_row_groups",
        "source_manifest_sha256": compute_file_sha256(src_manifest_path),
        "source_manifest": str(src_manifest_path.resolve()),
        "num_holdout_row_groups": all_holdout_count,
        "num_row_groups_used": len(groups),
        "subset": len(groups) != all_holdout_count,
        "empty_docs_dropped": empty_docs,
        "docs_parquet": HOLDOUT_DOCS_NAME,
        "docs_parquet_sha256": compute_file_sha256(out / HOLDOUT_DOCS_NAME),
    }
    _atomic_write_json(out / "manifest.json", manifest)
    verify_manifest(out / "manifest.json", tok_dir)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True, help="Corpus manifest.json (or its directory).")
    p.add_argument("--data-files", type=Path, required=True, help="Parquet directory/glob/file the corpus was prepared from.")
    p.add_argument("--tokenizer-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--shard-tokens", type=int, default=DEFAULT_SHARD_TOKENS)
    p.add_argument("--shuffle-seed", type=int, default=DEFAULT_SHUFFLE_SEED)
    p.add_argument("--max-row-groups", type=int, default=None, help="Smoke runs: only the first N holdout row groups.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    manifest = build_holdout(
        args.manifest,
        args.data_files,
        args.tokenizer_dir,
        args.out_dir,
        shard_tokens=args.shard_tokens,
        shuffle_seed=args.shuffle_seed,
        max_row_groups=args.max_row_groups,
    )
    h = manifest["holdout"]
    print(
        f"Holdout written to {args.out_dir}: {h['num_row_groups_used']}/{h['num_holdout_row_groups']} row groups, "
        f"{manifest['doc_counts']['train_nonempty_docs']:,} docs, {manifest['token_counts']['train']:,} tokens "
        f"in {len(manifest['shards']['train_shards'])} shard(s); val.bin copied ({manifest['token_counts']['val']:,} tokens).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
