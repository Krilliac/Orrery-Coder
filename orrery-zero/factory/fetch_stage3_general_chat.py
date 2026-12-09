"""Fetch a clean, MIT-licensed general-chat & multi-turn conversational slice
(`HuggingFaceH4/ultrachat_200k`, MIT) and normalize into Orrery native-token
assistant-only-loss-masked `"segments"` JSONL for Stage 3 local SFT polish
(or optional Stage 2 v3 refresh).

Strictly CPU-only, uses `hf_hub_download` (no streaming stalls), `HF_HUB_DISABLE_XET=1`,
and filters out verbose AI-slop boilerplate, refusals, or giant essays so Orrery 1B
stays crisp, helpful, and natural.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("HF_HUB_CACHE", r"D:\hf-cache\hub")

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

EOS_ID = 2
IM_START_ID = 4
IM_END_ID = 5
FILE_SEP_ID = 15

# Filter out identity-polluting or robotic boilerplate phrases
BOILERPLATE_RE = re.compile(
    r"(?i)(as an ai language model|i am an ai developed by|openai|anthropic|chatgpt|claude|llama|qwen|mistral|i don't have personal feelings|cannot browse the internet as of my knowledge cutoff)"
)


def _seg(text: str = "", *, supervised: bool = False, special_id: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"text": text, "supervised": bool(supervised)}
    if special_id is not None:
        out["special_id"] = int(special_id)
    return out


def format_conversation(messages: list[dict[str, Any]], doc_id: str) -> dict[str, Any] | None:
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    cleaned: list[tuple[str, str]] = []
    total_chars = 0
    for msg in messages:
        role = str(msg.get("role") or "").strip().lower()
        content = str(msg.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            return None
        if role == "assistant" and BOILERPLATE_RE.search(content):
            return None
        # Keep turns crisp for a 1B model (no 10KB rambling essays)
        if len(content) > 2600:
            return None
        total_chars += len(content)
        cleaned.append((role, content))

    # Require alternating user -> assistant starting with user, ending with assistant
    if cleaned[0][0] != "user" or cleaned[-1][0] != "assistant":
        return None
    if total_chars < 60 or total_chars > 7200:
        return None
    for i in range(1, len(cleaned)):
        if cleaned[i][0] == cleaned[i - 1][0]:
            return None

    # Outer <file_sep> (15) and <eos> (2) are added by _build_streaming_midtrain_family.
    # Emits canonical Orrery runtime format v1 (formats.CHAT_TEMPLATE_JINJA).
    segs: list[dict[str, Any]] = []
    for role, content in cleaned:
        sup = role == "assistant"
        segs.append(_seg("", supervised=False, special_id=IM_START_ID))
        if sup:
            segs.append(_seg("assistant\n", supervised=False))
            segs.append(_seg(content, supervised=True))
            segs.append(_seg("", supervised=True, special_id=IM_END_ID))
        else:
            segs.append(_seg(f"{role}\n", supervised=False))
            segs.append(_seg(content, supervised=False))
            segs.append(_seg("", supervised=False, special_id=IM_END_ID))
        segs.append(_seg("\n", supervised=False))
    return {"segments": segs, "meta": {"source": "HuggingFaceH4/ultrachat_200k", "license": "MIT", "doc_id": doc_id}}


def fetch_ultrachat(out_path: Path, max_rows: int = 20000, max_shards: int = 2) -> dict[str, Any]:
    api = HfApi()
    repo_id = "HuggingFaceH4/ultrachat_200k"
    tree = list(api.list_repo_tree(repo_id, repo_type="dataset", path_in_repo="data"))
    parquets = sorted([item.path for item in tree if getattr(item, "path", "").endswith(".parquet") and "train_sft" in item.path])
    if not parquets:
        raise RuntimeError(f"No train_sft parquet shards found in {repo_id}")

    selected = parquets[:max_shards]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen = 0
    kept = 0
    skipped = 0

    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for pq_rel in selected:
            if kept >= max_rows:
                break
            local_pq = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=pq_rel)
            pf = pq.ParquetFile(local_pq)
            for batch in pf.iter_batches(batch_size=2048, columns=["messages"]):
                col = batch.column(0).to_pylist()
                for msgs in col:
                    if kept >= max_rows:
                        break
                    seen += 1
                    row = format_conversation(msgs, f"uc_{seen}")
                    if row is None:
                        skipped += 1
                        continue
                    fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    kept += 1

    return {
        "repo_id": repo_id,
        "license": "MIT",
        "shards_used": selected,
        "rows_seen": seen,
        "rows_kept": kept,
        "rows_skipped_filter": skipped,
        "out_path": str(out_path),
        "size_bytes": out_path.stat().st_size,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch MIT general-chat slice for Orrery Stage 3 polish.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=20000)
    ap.add_argument("--max-shards", type=int, default=2)
    args = ap.parse_args()
    summary = fetch_ultrachat(args.out, max_rows=args.max_rows, max_shards=args.max_shards)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
