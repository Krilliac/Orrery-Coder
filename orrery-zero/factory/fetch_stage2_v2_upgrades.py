"""Download & normalize MIT-licensed Stage 2 v2 upgrade datasets into ``--out-dir``.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=-1`, `HF_HUB_DISABLE_XET=1`). Streams large parquet files and removes
temporary downloads after conversion so scratch disk stays bounded.

Sources (all MIT-licensed, ungated):
  1. `SWE-bench/SWE-smith-trajectories` (`data/tool-00000..00007-of-00008.parquet`, MIT):
     Resolved (`resolved == True`) real software-engineering coding-agent trajectories (`bash`, `str_replace_editor`,
     `pytest`), converted into Orrery native `segments` with exact special token IDs `16..19` (`<tool_call>`,
     `</tool_call>`, `<tool_response>`, `</tool_response>`) and cleanly windowed to fit inside 4096-token context.
  2. `bigcode/commitpackft` (MIT):
     Real commit-diff bug/feature edits across 16 target languages (`c++`, `c`, `c#`, `cmake`, `cuda`, `glsl`, `hlsl`,
     `powershell`, `batchfile`, `makefile`, `shell`, `sql`, `rust`, `typescript`, `javascript`, `python`).
  3. `OpenCoder-LLM/opc-sft-stage2` (MIT):
     All 4 splits (`educational_instruct`, `evol_instruct`, `mceval_instruct`, `package_instruct`).
  4. `ise-uiuc/Magicoder-OSS-Instruct-75K` (MIT):
     Multi-language OSS-seeded code instructions (`data-oss_instruct-decontaminated.jsonl`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

# SWE-agent / SWE-smith tool-split schemas (bash, submit, str_replace_editor). Saved on each window so
# a later pack can render the canonical eval ``<tools>`` block.
SWE_SMITH_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Execute a bash command in the terminal. Can be empty to view additional logs when previous "
                "exit code is `-1`. Can be `ctrl+c` to interrupt the currently running process."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute. Can be empty to view additional logs when previous exit code is `-1`. Can be `ctrl+c` to interrupt the currently running process.",
                    }
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "Finish the interaction when the task is complete OR if the assistant cannot proceed further with the task.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "str_replace_editor",
            "description": (
                "Custom editing tool for viewing, creating and editing files. State is persistent across command "
                "calls and discussions with the user."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The commands to run. Allowed options are: `view`, `create`, `str_replace`, `insert`, `undo_edit`.",
                        "enum": ["view", "create", "str_replace", "insert", "undo_edit"],
                    },
                    "path": {
                        "type": "string",
                        "description": "Absolute path to file or directory, e.g. `/repo/file.py` or `/repo`.",
                    },
                    "file_text": {
                        "type": "string",
                        "description": "Required parameter of `create` command, with the content of the file to be created.",
                    },
                    "old_str": {
                        "type": "string",
                        "description": "Required parameter of `str_replace` command containing the string in `path` to replace.",
                    },
                    "new_str": {
                        "type": "string",
                        "description": "Optional parameter of `str_replace` command containing the new string (if not given, no string will be added). Required parameter of `insert` command containing the string to insert.",
                    },
                    "insert_line": {
                        "type": "integer",
                        "description": "Required parameter of `insert` command. The `new_str` will be inserted AFTER the line `insert_line` of `path`.",
                    },
                    "view_range": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Optional parameter of `view` command when `path` points to a file. If none is given, the full file is shown. If provided, the file will be shown in the indicated line number range, e.g. [11, 12] will show lines 11 and 12.",
                    },
                },
                "required": ["command", "path"],
            },
        },
    },
]


# Fixed tok32k_ml_v2 special token IDs (Orrery runtime format v1: text role headers, tool responses in user turn)
ID_IM_START = 4
ID_IM_END = 5
ID_TOOL_CALL = 16
ID_TOOL_CALL_END = 17
ID_TOOL_RESPONSE = 18
ID_TOOL_RESPONSE_END = 19
ID_THINK = 20
ID_THINK_END = 21

COMMITPACK_LANGS: tuple[str, ...] = (
    "c++",
    "c",
    "c#",
    "cmake",
    "cuda",
    "glsl",
    "hlsl",
    "powershell",
    "batchfile",
    "makefile",
    "shell",
    "sql",
    "rust",
    "typescript",
    "javascript",
    "python",
)

OPC_FILES: tuple[str, ...] = (
    "educational_instruct/train-00000-of-00001.parquet",
    "evol_instruct/train-00000-of-00001.parquet",
    "mceval_instruct/train-00000-of-00001.parquet",
    "package_instruct/train-00000-of-00002.parquet",
    "package_instruct/train-00001-of-00002.parquet",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _seg(text: str = "", special_id: int | None = None, supervised: bool = False) -> dict[str, Any]:
    return {"text": text, "special_id": special_id, "supervised": supervised}


def _extract_content_text(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("text") or item.get("content")
                if isinstance(t, str):
                    parts.append(t)
        return "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return str(raw).strip()


def _clip_obs(text: str, max_chars: int = 2400) -> str:
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.65)
    tail = max_chars - head - 30
    return text[:head].rstrip() + "\n... [output truncated] ...\n" + text[-tail:].lstrip()


def _turn_to_segs(msg: dict[str, Any]) -> tuple[list[dict[str, Any]], bool, int]:
    """Convert one SWE-smith message dict to Orrery segments; returns (segs, is_supervised_assistant, approx_chars)."""
    role = str(msg.get("role") or "").lower().strip()
    content = _extract_content_text(msg.get("content"))
    tool_calls = msg.get("tool_calls")
    segs: list[dict[str, Any]] = []

    if role == "system":
        if not content:
            return [], False, 0
        segs = [_seg("", ID_IM_START, False), _seg("system\n", None, False), _seg(content[:1200], None, False), _seg("", ID_IM_END, False), _seg("\n", None, False)]
        return segs, False, len(content[:1200])

    if role == "user":
        if not content:
            return [], False, 0
        clipped = _clip_obs(content, 3000)
        segs = [_seg("", ID_IM_START, False), _seg("user\n", None, False), _seg(clipped, None, False), _seg("", ID_IM_END, False), _seg("\n", None, False)]
        return segs, False, len(clipped)

    if role in ("tool", "observation", "function"):
        clipped = _clip_obs(content, 2400)
        if not clipped:
            return [], False, 0
        segs = [
            _seg("", ID_IM_START, False),
            _seg("user\n", None, False),
            _seg("", ID_TOOL_RESPONSE, False),
            _seg("\n" + clipped + "\n", None, False),
            _seg("", ID_TOOL_RESPONSE_END, False),
            _seg("", ID_IM_END, False),
            _seg("\n", None, False),
        ]
        return segs, False, len(clipped)

    if role == "assistant":
        rendered_calls: list[str] = []
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                name = str(fn.get("name") or "").strip()
                raw_args = fn.get("arguments")
                if not name:
                    continue
                if isinstance(raw_args, str):
                    try:
                        args_obj = json.loads(raw_args)
                    except json.JSONDecodeError:
                        args_obj = raw_args
                else:
                    args_obj = raw_args
                rendered_calls.append(json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False))
        body_text = _clip_obs(content, 2000)
        if not body_text and not rendered_calls:
            return [], False, 0
        segs.extend([_seg("", ID_IM_START, False), _seg("assistant\n", None, False)])
        char_len = 0
        if body_text:
            segs.append(_seg(body_text + ("\n" if rendered_calls else ""), None, True))
            char_len += len(body_text)
        for idx, cjson in enumerate(rendered_calls):
            if idx > 0:
                segs.append(_seg("\n", None, True))
            segs.append(_seg("", ID_TOOL_CALL, True))
            segs.append(_seg("\n" + cjson + "\n", None, True))
            segs.append(_seg("", ID_TOOL_CALL_END, True))
            char_len += len(cjson) + 20
        segs.extend([_seg("", ID_IM_END, True), _seg("\n", None, False)])
        return segs, True, char_len

    return [], False, 0


def window_swe_trajectory(raw_msgs: Any, *, max_window_chars: int = 12_500) -> list[dict[str, Any]]:
    """Split a resolved SWE-smith multi-turn trajectory into 4K-fitting Orrery `segments` rows (zero patch truncation)."""
    msgs = json.loads(raw_msgs) if isinstance(raw_msgs, str) else raw_msgs
    if not isinstance(msgs, list) or len(msgs) < 3:
        return []
    converted: list[tuple[list[dict[str, Any]], bool, int]] = []
    i_m = 0
    while i_m < len(msgs):
        m = msgs[i_m]
        if not isinstance(m, dict):
            i_m += 1
            continue
        role_m = str(m.get("role") or "").lower().strip()
        if role_m in ("tool", "observation", "function"):
            # Merge consecutive tool responses into a single `<|im_start|>user` turn per formats.CHAT_TEMPLATE_JINJA.
            tool_segs: list[dict[str, Any]] = [_seg("", ID_IM_START, False), _seg("user", None, False)]
            t_chars = 0
            any_t = False
            while i_m < len(msgs) and isinstance(msgs[i_m], dict) and str(msgs[i_m].get("role") or "").lower().strip() in ("tool", "observation", "function"):
                clipped = _clip_obs(_extract_content_text(msgs[i_m].get("content")), 2400)
                if clipped:
                    any_t = True
                    tool_segs.extend([
                        _seg("\n", None, False),
                        _seg("", ID_TOOL_RESPONSE, False),
                        _seg("\n" + clipped + "\n", None, False),
                        _seg("", ID_TOOL_RESPONSE_END, False),
                    ])
                    t_chars += len(clipped)
                i_m += 1
            if any_t:
                tool_segs.extend([_seg("", ID_IM_END, False), _seg("\n", None, False)])
                converted.append((tool_segs, False, t_chars))
            continue
        item = _turn_to_segs(m)
        if item[0]:
            converted.append(item)
        i_m += 1
    if not converted:
        return []

    # Preserve system + initial issue prompt as header on every window so the model always sees the task!
    header_segs: list[dict[str, Any]] = []
    header_chars = 0
    body_start = 0
    for i, (segs, is_asst, clen) in enumerate(converted[:2]):
        if not is_asst:
            header_segs.extend(segs)
            header_chars += clen
            body_start = i + 1
        else:
            break
    body = converted[body_start:]
    if not body:
        return []

    rows: list[dict[str, Any]] = []
    cur_segs: list[dict[str, Any]] = list(header_segs)
    cur_chars = header_chars
    cur_has_sup = False
    for segs, is_asst, clen in body:
        if cur_has_sup and (cur_chars + clen > max_window_chars):
            rows.append({"segments": cur_segs, "tools": SWE_SMITH_TOOLS})
            cur_segs = list(header_segs)
            cur_chars = header_chars
            cur_has_sup = False
        cur_segs.extend(segs)
        cur_chars += clen
        if is_asst:
            cur_has_sup = True
    if cur_has_sup:
        rows.append({"segments": cur_segs, "tools": SWE_SMITH_TOOLS})
    return rows


def fetch_and_normalize_v2(
    *,
    out_dir: Path,
    cache_dir: Path,
    swe_shards: int = 8,
    max_cp_per_lang: int = 40_000,
    keep_temp: bool = False,
) -> dict[str, Any]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    dl_root = Path(cache_dir)
    dl_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"schema": "orrery-stage2-v2-upgrades-v1", "timestamp_utc": datetime.now(timezone.utc).isoformat(), "sources": {}}

    # 1. Magicoder-OSS-Instruct-75K (MIT)
    mag_src = dl_root / "mag" / "data-oss_instruct-decontaminated.jsonl"
    if not mag_src.is_file():
        hf_hub_download("ise-uiuc/Magicoder-OSS-Instruct-75K", "data-oss_instruct-decontaminated.jsonl", repo_type="dataset", local_dir=str(dl_root / "mag"))
    mag_out = out_root / "magicoder_oss_75k.jsonl"
    mag_kept = 0
    with mag_src.open("r", encoding="utf-8", errors="replace") as fin, mag_out.open("w", encoding="utf-8", newline="\n") as fout:
        for line in fin:
            if not line.strip():
                continue
            r = json.loads(line)
            p = str(r.get("problem") or "").strip()
            s = str(r.get("solution") or "").strip()
            if len(p) >= 16 and len(s) >= 16:
                fout.write(json.dumps({"prompt": p, "response": s}, ensure_ascii=False) + "\n")
                mag_kept += 1
    summary["sources"]["magicoder_oss_75k"] = {"dataset": "ise-uiuc/Magicoder-OSS-Instruct-75K", "license": "mit", "kept": mag_kept, "file": mag_out.name, "size_bytes": mag_out.stat().st_size, "sha256": _sha256_file(mag_out)}
    print(f"[fetch_v2] magicoder_oss_75k: {mag_kept:,} rows", flush=True)

    # 2. OpenCoder-LLM/opc-sft-stage2 (MIT, all 4 splits: educational, evol, mceval multi-lang, package)
    opc_out = out_root / "opc_sft_stage2.jsonl"
    opc_kept = 0
    with opc_out.open("w", encoding="utf-8", newline="\n") as fout:
        for rel in OPC_FILES:
            lp = dl_root / "opc" / rel
            fresh = False
            if not lp.is_file():
                hf_hub_download("OpenCoder-LLM/opc-sft-stage2", rel, repo_type="dataset", local_dir=str(dl_root / "opc"))
                fresh = True
            pf = pq.ParquetFile(lp)
            for rg in range(pf.num_row_groups):
                for r in pf.read_row_group(rg, columns=["instruction", "output"]).to_pylist():
                    ins = str(r.get("instruction") or "").strip()
                    outp = str(r.get("output") or "").strip()
                    if len(ins) >= 16 and len(outp) >= 16 and len(ins) + len(outp) <= 16_000:
                        fout.write(json.dumps({"prompt": ins, "response": outp}, ensure_ascii=False) + "\n")
                        opc_kept += 1
            if fresh and not keep_temp:
                try:
                    lp.unlink()
                except OSError:
                    pass
    summary["sources"]["opc_sft_stage2"] = {"dataset": "OpenCoder-LLM/opc-sft-stage2", "license": "mit", "kept": opc_kept, "file": opc_out.name, "size_bytes": opc_out.stat().st_size, "sha256": _sha256_file(opc_out)}
    print(f"[fetch_v2] opc_sft_stage2: {opc_kept:,} rows", flush=True)

    # 3. bigcode/commitpackft (MIT, 16 target languages: C++, C, C#, CMake, CUDA, GLSL, HLSL, PS1, Batch, Makefile, Shell, SQL, Rust, TS, JS, Python)
    cp_out = out_root / "commitpackft_multilang_repairs.jsonl"
    cp_counts: dict[str, int] = {}
    cp_total = 0
    with cp_out.open("w", encoding="utf-8", newline="\n") as fout:
        for lang in COMMITPACK_LANGS:
            rel = f"data/{lang}/data.jsonl"
            lp = dl_root / "cp" / rel
            fresh = False
            try:
                if not lp.is_file():
                    hf_hub_download("bigcode/commitpackft", rel, repo_type="dataset", local_dir=str(dl_root / "cp"))
                    fresh = True
            except Exception as exc:
                print(f"[fetch_v2] commitpackft skip {lang}: {exc}", flush=True)
                continue
            kept_l = 0
            with lp.open("r", encoding="utf-8", errors="replace") as fin:
                for line in fin:
                    if kept_l >= max_cp_per_lang:
                        break
                    if not line.strip():
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    old_c = str(r.get("old_contents") or "")
                    new_c = str(r.get("new_contents") or "")
                    subj = str(r.get("subject") or r.get("message") or "").strip()
                    fname = str(r.get("new_file") or r.get("old_file") or f"file.{lang}").strip()
                    lang_lbl = str(r.get("lang") or lang).strip()
                    if not subj or old_c == new_c or len(old_c) < 20 or len(new_c) < 20:
                        continue
                    if len(old_c) + len(new_c) > 12_000:
                        continue
                    prompt = (
                        f"Edit `{fname}` ({lang_lbl}) to apply the following fix/change:\n"
                        f"{subj}\n\n"
                        f"Current file:\n```\n{old_c.rstrip()}\n```"
                    )
                    resp = f"Updated `{fname}`:\n```\n{new_c.rstrip()}\n```"
                    fout.write(json.dumps({"prompt": prompt, "response": resp}, ensure_ascii=False) + "\n")
                    kept_l += 1
                    cp_total += 1
            cp_counts[lang] = kept_l
            if fresh and not keep_temp:
                try:
                    lp.unlink()
                except OSError:
                    pass
    summary["sources"]["commitpackft_multilang_repairs"] = {"dataset": "bigcode/commitpackft", "license": "mit", "kept": cp_total, "per_lang": cp_counts, "file": cp_out.name, "size_bytes": cp_out.stat().st_size, "sha256": _sha256_file(cp_out)}
    print(f"[fetch_v2] commitpackft: {cp_total:,} repair rows across {len(cp_counts)} languages", flush=True)

    # 4. SWE-bench/SWE-smith-trajectories (MIT, resolved=True tool-calling coding-agent trajectories, windowed to 4K!)
    swe_out = out_root / "swe_smith_agent_tool.jsonl"
    swe_trajs = 0
    swe_windows = 0
    n_swe = min(max(1, int(swe_shards)), 8)
    with swe_out.open("w", encoding="utf-8", newline="\n") as fout:
        for i in range(n_swe):
            rel = f"data/tool-{i:05d}-of-00008.parquet"
            lp = dl_root / "swe" / rel
            fresh = False
            if not lp.is_file():
                hf_hub_download("SWE-bench/SWE-smith-trajectories", rel, repo_type="dataset", local_dir=str(dl_root / "swe"))
                fresh = True
            pf = pq.ParquetFile(lp)
            for rg in range(pf.num_row_groups):
                for r in pf.read_row_group(rg, columns=["messages", "resolved"]).to_pylist():
                    if str(r.get("resolved")).lower() != "true":
                        continue
                    wins = window_swe_trajectory(r.get("messages"))
                    if wins:
                        swe_trajs += 1
                        for w in wins:
                            fout.write(json.dumps(w, ensure_ascii=False) + "\n")
                            swe_windows += 1
            if fresh and not keep_temp:
                try:
                    lp.unlink()
                except OSError:
                    pass
            print(f"[fetch_v2] SWE-smith tool shard {i + 1}/{n_swe}: resolved_trajs={swe_trajs:,} windows={swe_windows:,}", flush=True)
    summary["sources"]["swe_smith_agent_tool"] = {"dataset": "SWE-bench/SWE-smith-trajectories", "license": "mit", "resolved_trajectories": swe_trajs, "windows": swe_windows, "file": swe_out.name, "size_bytes": swe_out.stat().st_size, "sha256": _sha256_file(swe_out)}

    summary["wall_seconds"] = round(time.perf_counter() - t0, 2)
    (out_root / "V2-UPGRADES-MANIFEST.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--swe-shards", type=int, default=8)
    ap.add_argument("--max-cp-per-lang", type=int, default=40_000)
    ap.add_argument("--keep-temp", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)
    res = fetch_and_normalize_v2(
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        swe_shards=args.swe_shards,
        max_cp_per_lang=args.max_cp_per_lang,
        keep_temp=args.keep_temp,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
