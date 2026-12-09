"""Fetch CC-BY-4.0 `tldr-pages/tldr` English CLI cheatsheets (common/windows/linux/osx)
and normalize them into canonical Orrery runtime format v1 (`formats.CHAT_TEMPLATE_JINJA`) JSONL.

Strictly CPU-only, stdlib-only, filters out destructive commands (`rm -rf /`, `mkfs`, `dd of=/dev`, `format `),
zero personal data, ~4,000+ clean command-line task -> command pairs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

ID_IM_START = 4
ID_IM_END = 5

TLDR_TARBALL_URL = "https://github.com/tldr-pages/tldr/archive/refs/heads/main.tar.gz"
DESTRUCTIVE_RE = re.compile(
    r"(?i)(\brm\s+-[^\n]*rf\s+/(\s|$)|\bmkfs\b|\bdd\s+[^\n]*of=/dev/|\bfdisk\b|\bparted\b|\bformat\s+[a-z]:|\bshred\b|\bwipefs\b)"
)


def _seg(text: str = "", special_id: int | None = None, supervised: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"text": text, "supervised": bool(supervised)}
    if special_id is not None:
        out["special_id"] = int(special_id)
    return out


def _parse_tldr_md(md: str) -> tuple[str, str, list[tuple[str, str]]] | None:
    lines = [ln.strip() for ln in md.splitlines()]
    title = ""
    desc_lines: list[str] = []
    examples: list[tuple[str, str]] = []
    cur_desc: str | None = None
    for ln in lines:
        if not ln:
            continue
        if ln.startswith("# ") and not title:
            title = ln[2:].strip()
        elif ln.startswith("> "):
            d = ln[2:].strip()
            if not d.lower().startswith("more information:"):
                desc_lines.append(d)
        elif ln.startswith("- "):
            cur_desc = ln[2:].strip().rstrip(":")
        elif ln.startswith("`") and ln.endswith("`") and len(ln) > 2 and cur_desc:
            cmd = ln[1:-1].strip()
            if DESTRUCTIVE_RE.search(cmd):
                return None  # Drop entire page if any destructive command appears (matches tldr_pages adapter)
            examples.append((cur_desc, cmd))
            cur_desc = None
    if not title or not examples:
        return None
    return title, " ".join(desc_lines), examples


def fetch_tldr(out_path: Path, url: str = TLDR_TARBALL_URL) -> dict[str, Any]:
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "orrery-tldr/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        raw_bytes = r.read()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept_pages = 0
    kept_rows = 0
    dropped_destructive = 0
    per_platform: dict[str, int] = {}

    with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as tf, out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".md"):
                continue
            parts = member.name.split("/")
            # Expected: tldr-main/pages/<platform>/<cmd>.md (English only — ignore pages.<lang>/)
            if len(parts) < 4 or parts[1] != "pages":
                continue
            platform = parts[2]
            if platform not in ("common", "windows", "linux", "osx"):
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            md = fobj.read().decode("utf-8", errors="replace")
            parsed = _parse_tldr_md(md)
            if parsed is None:
                dropped_destructive += 1
                continue
            title, desc, examples = parsed
            kept_pages += 1
            per_platform[platform] = per_platform.get(platform, 0) + 1

            # Emit 1 concise multi-example cheatsheet dialogue per command page in canonical ChatML v1
            plat_label = {"common": "cross-platform CLI", "windows": "Windows CLI", "linux": "Linux CLI", "osx": "macOS CLI"}[platform]
            user_q = f"Give concise `{title}` ({plat_label}) usage examples."
            ans_lines = []
            if desc:
                ans_lines.append(desc)
                ans_lines.append("")
            for ex_desc, ex_cmd in examples[:8]:
                ans_lines.append(f"- {ex_desc}: `{ex_cmd}`")
            ans_text = "\n".join(ans_lines).strip()
            row = {
                "segments": [
                    _seg("", ID_IM_START, False),
                    _seg("user\n", None, False),
                    _seg(user_q, None, False),
                    _seg("", ID_IM_END, False),
                    _seg("\n", None, False),
                    _seg("", ID_IM_START, False),
                    _seg("assistant\n", None, False),
                    _seg(ans_text, None, True),
                    _seg("", ID_IM_END, True),
                    _seg("\n", None, False),
                ],
                "meta": {"source": "tldr_pages_cc_by_4", "platform": platform, "command": title},
            }
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            kept_rows += 1

    return {
        "out_path": str(out_path),
        "license": "cc-by-4.0",
        "kept_pages": kept_pages,
        "kept_rows": kept_rows,
        "dropped_or_skipped": dropped_destructive,
        "per_platform": per_platform,
        "size_bytes": out_path.stat().st_size,
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "wall_seconds": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch CC-BY-4.0 tldr-pages CLI cheatsheets into ChatML v1 JSONL.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = fetch_tldr(args.out)
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
