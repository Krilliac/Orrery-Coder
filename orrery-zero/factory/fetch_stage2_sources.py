"""Download and normalize open-licensed Stage 2 instruct & tool/chat/test JSONL sources into ``--out-dir``.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=-1`, `HF_HUB_DISABLE_XET=1`). Streams `nvidia/OpenCodeInstruct` shards
one-by-one and deletes each temporary parquet file immediately after conversion so peak scratch disk stays ~150 MB.

Open-licensed sources:
  1. `nvidia/OpenCodeInstruct` (CC-BY-4.0, ungated): filters `average_test_score == 1.0` (100% unit-test passing
     solutions) into `opencode_instruct.jsonl`, and extracts verified unit-test generation examples into
     `oci_unit_tests.jsonl`.
  2. `bigcode/self-oss-instruct-sc2-exec-filter-50k` (ODC-BY, ungated): execution-filtered Python instruct rows
     (`instruction` -> `response`) into `self_oss_instruct.jsonl`.
  3. `glaiveai/glaive-function-calling-v2` (Apache-2.0, ungated) + `NousResearch/hermes-function-calling-v1`
     (Apache-2.0, ungated): normalized into Orrery v1 ChatML `segments` rows (`<|im_start|>`=4, `<|im_end|>`=5,
     text role headers `system\n`/`user\n`/`assistant\n`, tool calls `<tool_call>`=16/`</tool_call>`=17, and
     user-wrapped `<tool_response>`=18/`</tool_response>`=19) with assistant-only supervision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

# Fixed tok32k_ml_v2 special token IDs (Orrery runtime format v1: text role headers, tool responses in user turn)
ID_IM_START = 4
ID_IM_END = 5
ID_TOOL_CALL = 16
ID_TOOL_CALL_END = 17
ID_TOOL_RESPONSE = 18
ID_TOOL_RESPONSE_END = 19
ID_THINK = 20
ID_THINK_END = 21

_GLAIVE_TURN_RE = re.compile(r"(?:^|\n\s*)(USER|ASSISTANT|FUNCTION RESPONSE):\s*", re.MULTILINE)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_TOOL_RESP_TAG_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _seg(text: str = "", special_id: int | None = None, supervised: bool = False) -> dict[str, Any]:
    return {"text": text, "special_id": special_id, "supervised": supervised}


def _append_assistant_segments(segs: list[dict[str, Any]], text: str) -> bool:
    """Append an assistant turn as Orrery v1 segments, turning `<tool_call>...</tool_call>` into token IDs 16/17."""
    cleaned = text.replace("<|endoftext|>", "").strip()
    if not cleaned:
        return False
    segs.append(_seg("", ID_IM_START, False))
    segs.append(_seg("assistant\n", None, False))
    pos = 0
    matched_any = False
    for m in _TOOL_CALL_TAG_RE.finditer(cleaned):
        pre = cleaned[pos : m.start()].strip()
        if pre:
            segs.append(_seg(("\n" if matched_any else "") + pre + "\n", None, True))
        elif matched_any:
            segs.append(_seg("\n", None, True))
        matched_any = True
        payload = m.group(1).strip()
        segs.append(_seg("", ID_TOOL_CALL, True))
        segs.append(_seg("\n" + payload + "\n", None, True))
        segs.append(_seg("", ID_TOOL_CALL_END, True))
        pos = m.end()
    tail = cleaned[pos:].strip()
    if tail:
        segs.append(_seg(("\n" if matched_any else "") + tail, None, True))
    segs.append(_seg("", ID_IM_END, True))
    segs.append(_seg("\n", None, False))
    return True


def _append_tool_segments(segs: list[dict[str, Any]], text_or_texts: str | Sequence[str]) -> None:
    """Append one or more consecutive tool responses as a single Orrery v1 user-wrapped turn (IDs 18/19)."""
    raw_items = [text_or_texts] if isinstance(text_or_texts, str) else list(text_or_texts)
    payloads: list[str] = []
    for raw in raw_items:
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        matches = list(_TOOL_RESP_TAG_RE.finditer(cleaned))
        if matches:
            for m in matches:
                p = m.group(1).strip()
                if p:
                    payloads.append(p)
        else:
            payloads.append(cleaned)
    if not payloads:
        return
    segs.append(_seg("", ID_IM_START, False))
    segs.append(_seg("user\n", None, False))
    for idx, payload in enumerate(payloads):
        if idx > 0:
            segs.append(_seg("\n", None, False))
        segs.append(_seg("", ID_TOOL_RESPONSE, False))
        segs.append(_seg("\n" + payload + "\n", None, False))
        segs.append(_seg("", ID_TOOL_RESPONSE_END, False))
    segs.append(_seg("", ID_IM_END, False))
    segs.append(_seg("\n", None, False))


def _append_plain_turn(segs: list[dict[str, Any]], role: str, text: str) -> None:
    cleaned = text.strip()
    if not cleaned:
        return
    segs.append(_seg("", ID_IM_START, False))
    segs.append(_seg(f"{role}\n", None, False))
    segs.append(_seg(cleaned, None, False))
    segs.append(_seg("", ID_IM_END, False))
    segs.append(_seg("\n", None, False))


def convert_glaive_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Convert one `glaive-function-calling-v2` dialogue into an Orrery native `segments` row."""
    sys_raw = str(row.get("system") or "").strip()
    if sys_raw.startswith("SYSTEM:"):
        sys_raw = sys_raw[len("SYSTEM:") :].strip()
    chat = str(row.get("chat") or "").strip()
    if not chat:
        return None

    matches = list(_GLAIVE_TURN_RE.finditer(chat))
    if not matches:
        return None

    segs: list[dict[str, Any]] = []
    if sys_raw:
        _append_plain_turn(segs, "system", sys_raw)

    has_supervised = False
    pending_tools: list[str] = []
    for idx, m in enumerate(matches):
        role_tag = m.group(1)
        body_start = m.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(chat)
        body = chat[body_start:body_end].replace("<|endoftext|>", "").strip()
        if not body:
            continue
        if role_tag == "FUNCTION RESPONSE":
            pending_tools.append(body)
            continue
        if pending_tools:
            _append_tool_segments(segs, pending_tools)
            pending_tools.clear()
        if role_tag == "USER":
            _append_plain_turn(segs, "user", body)
        elif role_tag == "ASSISTANT":
            # Glaive emits `<functioncall> {"name": ..., "arguments": ...}` without closing tag.
            if "<functioncall>" in body:
                before, after = body.split("<functioncall>", 1)
                call_payload = after.strip()
                # Normalize Glaive's single-quoted `'arguments': '{...}'` wrapper cleanly if valid JSON-ish.
                rebuilt = (before.strip() + "\n" if before.strip() else "") + f"<tool_call>\n{call_payload}\n</tool_call>"
                if _append_assistant_segments(segs, rebuilt):
                    has_supervised = True
            else:
                if _append_assistant_segments(segs, body):
                    has_supervised = True
    if pending_tools:
        _append_tool_segments(segs, pending_tools)
    if not has_supervised:
        return None
    return {"segments": segs}


def convert_hermes_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Convert one `hermes-function-calling-v1` ShareGPT conversation into an Orrery native `segments` row."""
    convs = row.get("conversations")
    if not isinstance(convs, list) or not convs:
        return None
    segs: list[dict[str, Any]] = []
    has_supervised = False
    pending_tools: list[str] = []
    for turn in convs:
        if not isinstance(turn, dict):
            continue
        frm = str(turn.get("from") or "").lower().strip()
        val = str(turn.get("value") or "").strip()
        if not val:
            continue
        if frm in ("tool", "observation", "function"):
            pending_tools.append(val)
            continue
        if pending_tools:
            _append_tool_segments(segs, pending_tools)
            pending_tools.clear()
        if frm == "system":
            _append_plain_turn(segs, "system", val)
        elif frm in ("human", "user"):
            _append_plain_turn(segs, "user", val)
        elif frm in ("gpt", "assistant", "model"):
            if _append_assistant_segments(segs, val):
                has_supervised = True
    if pending_tools:
        _append_tool_segments(segs, pending_tools)
    if not has_supervised:
        return None
    return {"segments": segs}


def _parse_unit_tests_field(raw: Any) -> str | None:
    """Extract clean Python assert unit tests from an OpenCodeInstruct `unit_tests` string/list."""
    if raw is None:
        return None
    if isinstance(raw, list):
        items = [str(x).strip() for x in raw if str(x).strip()]
    elif isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                items = [str(x).strip() for x in parsed if str(x).strip()]
            else:
                items = [s]
        except json.JSONDecodeError:
            items = [s]
    else:
        return None
    if len(items) < 2:
        return None
    joined = "\n".join(items[:15])
    if len(joined) < 40 or len(joined) > 6000:
        return None
    return joined


def fetch_and_normalize(
    *,
    out_dir: Path,
    cache_dir: Path,
    oci_shards: int = 25,
    oci_min_score: float = 1.0,
    max_test_rows: int = 120_000,
    keep_temp_parquet: bool = False,
) -> dict[str, Any]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    dl_root = Path(cache_dir)
    dl_root.mkdir(parents=True, exist_ok=True)

    # 1. Self-OSS-Instruct (ODC-BY, ~50.7k execution-filtered Python rows)
    self_oss_pq = dl_root / "self_oss" / "data" / "train-00000-of-00001.parquet"
    if not self_oss_pq.is_file():
        hf_hub_download(
            "bigcode/self-oss-instruct-sc2-exec-filter-50k",
            "data/train-00000-of-00001.parquet",
            repo_type="dataset",
            local_dir=str(dl_root / "self_oss"),
        )
    self_oss_out = out_root / "self_oss_instruct.jsonl"
    self_oss_kept = 0
    tbl_s = pq.read_table(self_oss_pq, columns=["instruction", "response"])
    with self_oss_out.open("w", encoding="utf-8", newline="\n") as fh:
        for r in tbl_s.to_pylist():
            ins = str(r.get("instruction") or "").strip()
            resp = str(r.get("response") or "").strip()
            if len(ins) >= 16 and len(resp) >= 16:
                fh.write(json.dumps({"prompt": ins, "response": resp}, ensure_ascii=False) + "\n")
                self_oss_kept += 1
    print(f"[fetch_stage2] self_oss_instruct: {self_oss_kept:,} rows -> {self_oss_out}", flush=True)

    # 2. Glaive + Hermes -> tool_chat_dialogues.jsonl (Apache-2.0, exact native special tokens 16..19)
    glaive_path = dl_root / "glaive" / "glaive-function-calling-v2.json"
    if not glaive_path.is_file():
        hf_hub_download(
            "glaiveai/glaive-function-calling-v2",
            "glaive-function-calling-v2.json",
            repo_type="dataset",
            local_dir=str(dl_root / "glaive"),
        )
    hermes_files = ("func-calling.json", "func-calling-singleturn.json", "json-mode-agentic.json")
    hermes_paths: list[Path] = []
    for hf_name in hermes_files:
        hp = dl_root / "hermes" / hf_name
        if not hp.is_file():
            hf_hub_download(
                "NousResearch/hermes-function-calling-v1",
                hf_name,
                repo_type="dataset",
                local_dir=str(dl_root / "hermes"),
            )
        hermes_paths.append(hp)

    tool_chat_out = out_root / "tool_chat_dialogues.jsonl"
    glaive_kept = 0
    hermes_kept = 0
    with tool_chat_out.open("w", encoding="utf-8", newline="\n") as fh:
        for row in json.loads(glaive_path.read_text(encoding="utf-8")):
            conv = convert_glaive_row(row)
            if conv is not None:
                fh.write(json.dumps(conv, ensure_ascii=False) + "\n")
                glaive_kept += 1
        for hp in hermes_paths:
            for row in json.loads(hp.read_text(encoding="utf-8")):
                conv = convert_hermes_row(row)
                if conv is not None:
                    fh.write(json.dumps(conv, ensure_ascii=False) + "\n")
                    hermes_kept += 1
    print(
        f"[fetch_stage2] tool_chat_dialogues: glaive={glaive_kept:,} + hermes={hermes_kept:,} -> {tool_chat_out}",
        flush=True,
    )

    # 3. OpenCodeInstruct (CC-BY-4.0, streamed shard-by-shard, filtering average_test_score >= oci_min_score)
    oci_out = out_root / "opencode_instruct.jsonl"
    oci_tests_out = out_root / "oci_unit_tests.jsonl"
    oci_seen = 0
    oci_kept = 0
    oci_tests_kept = 0
    total_shards = min(max(1, int(oci_shards)), 50)
    with (
        oci_out.open("w", encoding="utf-8", newline="\n") as fh_ins,
        oci_tests_out.open("w", encoding="utf-8", newline="\n") as fh_tst,
    ):
        for s_idx in range(total_shards):
            rel_pq = f"data/train-{s_idx:05d}-of-00050.parquet"
            local_pq = dl_root / "oci" / rel_pq
            downloaded_fresh = False
            if not local_pq.is_file():
                hf_hub_download(
                    "nvidia/OpenCodeInstruct",
                    rel_pq,
                    repo_type="dataset",
                    local_dir=str(dl_root / "oci"),
                )
                downloaded_fresh = True
            pf = pq.ParquetFile(local_pq)
            for rg in range(pf.num_row_groups):
                batch = pf.read_row_group(rg, columns=["input", "output", "average_test_score", "unit_tests"]).to_pylist()
                for r in batch:
                    oci_seen += 1
                    raw_sc = r.get("average_test_score")
                    try:
                        score = float(raw_sc) if raw_sc not in (None, "") else -1.0
                    except (TypeError, ValueError):
                        score = -1.0
                    if score < oci_min_score:
                        continue
                    inp = str(r.get("input") or "").strip()
                    outp = str(r.get("output") or "").strip()
                    if len(inp) < 16 or len(outp) < 16:
                        continue
                    fh_ins.write(json.dumps({"prompt": inp, "response": outp}, ensure_ascii=False) + "\n")
                    oci_kept += 1
                    if oci_tests_kept < max_test_rows and score == 1.0:
                        ut = _parse_unit_tests_field(r.get("unit_tests"))
                        if ut is not None:
                            t_prompt = (
                                "Write comprehensive unit test assertions to verify the following coding solution.\n\n"
                                f"Problem:\n{inp}\n\nSolution:\n{outp}"
                            )
                            t_resp = f"```python\n{ut}\n```"
                            fh_tst.write(json.dumps({"prompt": t_prompt, "response": t_resp}, ensure_ascii=False) + "\n")
                            oci_tests_kept += 1
            if downloaded_fresh and not keep_temp_parquet:
                try:
                    local_pq.unlink()
                except OSError:
                    pass
            if (s_idx + 1) % 5 == 0 or (s_idx + 1) == total_shards:
                print(
                    f"[fetch_stage2] OpenCodeInstruct {s_idx + 1}/{total_shards} shards | "
                    f"seen={oci_seen:,} | kept={oci_kept:,} | unit_tests={oci_tests_kept:,} | "
                    f"{time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    summary = {
        "schema": "orrery-stage2-raw-sources-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "sources": {
            "opencode_instruct": {
                "dataset": "nvidia/OpenCodeInstruct",
                "license": "cc-by-4.0",
                "shards_processed": total_shards,
                "min_test_score": oci_min_score,
                "seen": oci_seen,
                "kept": oci_kept,
                "file": oci_out.name,
                "size_bytes": oci_out.stat().st_size,
                "sha256": _sha256_file(oci_out),
            },
            "self_oss_instruct": {
                "dataset": "bigcode/self-oss-instruct-sc2-exec-filter-50k",
                "license": "odc-by",
                "kept": self_oss_kept,
                "file": self_oss_out.name,
                "size_bytes": self_oss_out.stat().st_size,
                "sha256": _sha256_file(self_oss_out),
            },
            "tool_chat_dialogues": {
                "datasets": [
                    {"id": "glaiveai/glaive-function-calling-v2", "license": "apache-2.0", "kept": glaive_kept},
                    {"id": "NousResearch/hermes-function-calling-v1", "license": "apache-2.0", "kept": hermes_kept},
                ],
                "kept": glaive_kept + hermes_kept,
                "file": tool_chat_out.name,
                "size_bytes": tool_chat_out.stat().st_size,
                "sha256": _sha256_file(tool_chat_out),
            },
            "oci_unit_tests": {
                "dataset": "nvidia/OpenCodeInstruct",
                "license": "cc-by-4.0",
                "kept": oci_tests_kept,
                "file": oci_tests_out.name,
                "size_bytes": oci_tests_out.stat().st_size,
                "sha256": _sha256_file(oci_tests_out),
            },
        },
    }
    manifest_out = out_root / "SOURCES-MANIFEST.json"
    manifest_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--oci-shards", type=int, default=25, help="Number of OpenCodeInstruct shards (1..50, 100k rows each)")
    ap.add_argument("--oci-min-score", type=float, default=1.0, help="Minimum average_test_score filter (default 1.0)")
    ap.add_argument("--max-test-rows", type=int, default=120_000, help="Cap extracted unit-test writing rows")
    ap.add_argument("--keep-temp-parquet", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)
    res = fetch_and_normalize(
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        oci_shards=args.oci_shards,
        oci_min_score=args.oci_min_score,
        max_test_rows=args.max_test_rows,
        keep_temp_parquet=args.keep_temp_parquet,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
