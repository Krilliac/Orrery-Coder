#!/usr/bin/env python3
"""Stack v3 prefilter, new-languages variant: one parquet shard in, one smaller parquet out.

Same filters and output schema as ``stackv3_prefilter.py`` (which keeps the 25 Stage 1 languages), but it keeps ONLY the
languages added on 2026-12-11: assembly (the 26th language) and the provisional HLSL, GLSL, CUDA, WGSL, XML and TOML. The
two passes are disjoint, so their outputs can be gated together or separately.

Keeps the files of HuggingFaceCode/stack-v3-train (one row per repository, files nested) that
* have a go-enry language label listed in ``LABELS`` below,
* are classified ``license_type == "permissive"`` by the dataset (``no_license`` is dropped),
* are not vendored (``is_vendor``),
* are at most ``MAX_FILE_BYTES`` (1,000,000, the import gate's own limit, ``import_external/intake.py`` MetaSizeGate): the
  original pass has no size filter, but a file over the limit is dropped by the gate anyway, so this reduction is also
  lossless for the gate. It matters here because XML files over the limit are about a fifth of the XML bytes.
It keeps every date: the import gate applies the date window later.

Output: one row per kept file with its repository fields copied in, zstd parquet (columns as the original pass; ``lang`` holds
the new canonical key). ``LABELS`` mirrors ``import_external/extra_langs.EXTRA_LABEL_MAP``; a test pins the two together.
Usage: stackv3_prefilter_newlangs.py IN.parquet OUT.parquet   (prints one JSON line of stats, with a per-language breakdown)
"""
import json
import sys
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

LABELS = {
    "Assembly": "assembly", "Unix Assembly": "assembly", "Motorola 68K Assembly": "assembly", "Game Boy Assembly": "assembly",
    "HLSL": "hlsl", "GLSL": "glsl", "Cuda": "cuda", "WGSL": "wgsl", "XML": "xml", "TOML": "toml",
}
MAX_FILE_BYTES = 1_000_000
REPO_COLS = ["repo_path", "repo_id", "commit_id"]
META_FIELDS = ["stars", "forks", "repo_created_at", "is_fork", "commit_count"]
FILE_FIELDS = ["content_id", "content", "size_bytes", "file_path", "file_timestamp", "language", "license_type",
               "detected_licenses"]


def run(src: str, dst: str) -> dict:
    t0 = time.time()
    pf = pq.ParquetFile(src)
    labels = pa.array(sorted(LABELS))

    stats = {"repos": 0, "files": 0, "bytes": 0, "kept_files": 0, "kept_bytes": 0, "oversize_files": 0,
             "oversize_bytes": 0, "by_lang": {}}
    writer = None
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=REPO_COLS + ["github_metadata", "files"])
        stats["repos"] += t.num_rows
        files = t.column("files").combine_chunks()
        flat = pc.list_flatten(files)
        parent = pc.list_parent_indices(files)
        stats["files"] += len(flat)
        sizes = pc.struct_field(flat, "size_bytes")
        stats["bytes"] += pc.sum(sizes).as_py() or 0
        lang = pc.struct_field(flat, "language")
        mask = pc.and_(
            pc.and_(pc.is_in(lang, value_set=labels), pc.equal(pc.struct_field(flat, "license_type"), "permissive")),
            pc.invert(pc.fill_null(pc.struct_field(flat, "is_vendor"), False)),
        )
        mask = pc.fill_null(mask, False)
        big = pc.fill_null(pc.greater(sizes, MAX_FILE_BYTES), False)
        over = pc.and_(mask, big)
        stats["oversize_files"] += pc.sum(over).as_py() or 0
        stats["oversize_bytes"] += pc.sum(pc.filter(sizes, over)).as_py() or 0
        mask = pc.and_(mask, pc.invert(big))
        kept = pc.filter(flat, mask)
        if len(kept) == 0:
            continue
        idx = pc.filter(parent, mask)
        cols = {c: pc.take(t.column(c), idx) for c in REPO_COLS}
        meta = pc.take(t.column("github_metadata"), idx)
        for m in META_FIELDS:
            cols[m] = pc.struct_field(meta, m)
        for f in FILE_FIELDS:
            cols[f] = pc.struct_field(kept, f)
        cols["lang"] = pa.array([LABELS[x] for x in cols["language"].to_pylist()], pa.string())
        out = pa.table(cols)
        stats["kept_files"] += out.num_rows
        stats["kept_bytes"] += pc.sum(out.column("size_bytes")).as_py() or 0
        for lg, sz in zip(cols["lang"].to_pylist(), out.column("size_bytes").to_pylist()):
            e = stats["by_lang"].setdefault(lg, {"files": 0, "bytes": 0})
            e["files"] += 1
            e["bytes"] += sz or 0
        if writer is None:
            writer = pq.ParquetWriter(dst, out.schema, compression="zstd", compression_level=6)
        writer.write_table(out, row_group_size=20000)
    if writer is None:  # empty shard result: still write a valid, empty file so resume logic sees it as done
        pq.write_table(pa.table({"repo_path": pa.array([], pa.string())}), dst, compression="zstd")
    else:
        writer.close()
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2])))
