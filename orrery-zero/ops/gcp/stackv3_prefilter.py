#!/usr/bin/env python3
"""Stack v3 prefilter for Orrery Stage 2: one parquet shard in, one smaller parquet out.

Keeps the files of HuggingFaceCode/stack-v3-train (one row per repository, files nested) that
* have a go-enry language label in Stage 1's 25 languages (plus TSX/JSX, mapped to typescript/javascript),
* are classified ``license_type == "permissive"`` by the dataset (``no_license`` is dropped),
* are not vendored (``is_vendor``).
It keeps every date: the import gate applies the date window later. It is a coarse, lossless-for-the-gate
reduction (it only drops rows the gate would drop anyway), not a substitute for the gate.

Output: one row per kept file with its repository fields copied in, zstd parquet.
Usage: prefilter.py IN.parquet OUT.parquet   (prints one JSON line of stats)
"""
import json
import sys
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

LABELS = {
    "Batchfile": "batch", "C": "c", "C#": "csharp", "C++": "cpp", "CMake": "cmake", "CSS": "css",
    "Dockerfile": "dockerfile", "Go": "go", "HTML": "html", "JSON": "json", "Java": "java",
    "JavaScript": "javascript", "JSX": "javascript", "Kotlin": "kotlin", "Lua": "lua", "Makefile": "makefile",
    "Markdown": "markdown", "PHP": "php", "PowerShell": "powershell", "Python": "python", "Ruby": "ruby",
    "Rust": "rust", "SQL": "sql", "Shell": "shell", "TypeScript": "typescript", "TSX": "typescript", "YAML": "yaml",
}
REPO_COLS = ["repo_path", "repo_id", "commit_id"]
META_FIELDS = ["stars", "forks", "repo_created_at", "is_fork", "commit_count"]
FILE_FIELDS = ["content_id", "content", "size_bytes", "file_path", "file_timestamp", "language", "license_type",
               "detected_licenses"]


def run(src: str, dst: str) -> dict:
    t0 = time.time()
    pf = pq.ParquetFile(src)
    labels = pa.array(sorted(LABELS))

    stats = {"repos": 0, "files": 0, "bytes": 0, "kept_files": 0, "kept_bytes": 0}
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
