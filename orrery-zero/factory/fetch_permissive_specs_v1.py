"""Fetch permissive human-authored systems engineering specs (Rust RFCs MIT/Apache-2.0,
Go design proposals BSD-3-Clause, OpenAPI Specification Apache-2.0) into plain annealing JSONL.

Strictly CPU-only, stdlib-only, zero personal data, verified permissive licenses.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

SPEC_REPOS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("rust_rfcs", "mit-or-apache-2.0", "https://github.com/rust-lang/rfcs/archive/refs/heads/master.tar.gz", ("/text/",)),
    ("go_proposals", "bsd-3-clause", "https://github.com/golang/proposal/archive/refs/heads/master.tar.gz", ("/design/",)),
    ("openapi_spec", "apache-2.0", "https://github.com/OAI/OpenAPI-Specification/archive/refs/heads/main.tar.gz", ("/versions/",)),
)


def fetch_specs(out_path: Path) -> dict[str, Any]:
    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    per_repo: dict[str, int] = {}
    total_docs = 0
    total_chars = 0

    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for name, lic, url, path_hints in SPEC_REPOS:
            req = urllib.request.Request(url, headers={"User-Agent": "orrery-specs/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    raw = r.read()
            except Exception as exc:
                print(f"[specs] WARN failed {name}: {exc}", flush=True)
                per_repo[name] = 0
                continue
            got = 0
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
                for m in tf.getmembers():
                    if not m.isfile() or not m.name.endswith(".md"):
                        continue
                    if not any(h in m.name for h in path_hints):
                        continue
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    txt = fobj.read().decode("utf-8", errors="replace").replace("\r\n", "\n").strip()
                    if not (500 <= len(txt) <= 14500):
                        continue
                    rel = m.name.split("/", 1)[1] if "/" in m.name else m.name
                    doc_text = f"# Spec: {name}/{rel}\n\n{txt}"
                    row = {
                        "segments": [{"text": doc_text, "supervised": True}],
                        "meta": {"source": name, "license": lic, "path": rel},
                    }
                    fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    got += 1
                    total_docs += 1
                    total_chars += len(doc_text)
            per_repo[name] = got
            print(f"[specs] {name}: docs={got}", flush=True)

    if total_docs == 0:
        out_path.unlink(missing_ok=True)
        raise RuntimeError("Failed to fetch any permissive spec documents (all sources failed or empty).")
    return {
        "out_path": str(out_path),
        "total_docs": total_docs,
        "total_chars": total_chars,
        "est_tokens": int(total_chars / 3.6),
        "per_repo": per_repo,
        "size_bytes": out_path.stat().st_size,
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "wall_seconds": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch permissive Rust RFCs, Go proposals, and OpenAPI specs.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = fetch_specs(args.out)
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
