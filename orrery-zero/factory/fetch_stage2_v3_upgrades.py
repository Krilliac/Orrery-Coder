"""Download & normalize permissive, ungated Stage 2 v3 upgrade datasets into canonical Orrery runtime format v1.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=-1`, `HF_HUB_DISABLE_XET=1`). Streams parquet/JSON files one at a time
and cleans temporary HF download blobs from scratch cache after conversion so `D:` disk stays lean.

All sources are permissive & ungated (verified 2026-12-09):
  1. `HuggingFaceTB/finemath` (`finemath-4plus`, ODC-BY): high-density math/algorithmic annealing prose.
  2. `nvidia/OpenMathInstruct-2` (CC-BY-4.0): crisp step-by-step math problem -> solution ChatML v1 dialogues.
  3. `open-r1/OpenR1-Math-220k` (Apache-2.0): verified compact `<think>...</think>` math reasoning (`<= 1200` chars).
  4. `nvidia/OpenCodeReasoning` (CC-BY-4.0): compact `<think>...</think>` code reasoning (`<= 1400` chars).
  5. `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2` + `fineweb-edu-dedup`, ODC-BY): clean CS/STEM/general prose.
  6. `gretelai/synthetic_text_to_sql` (Apache-2.0): SQL + schema + explanation dialogues.
  7. `Team-ACE/ToolACE` (Apache-2.0): parallel, multi-turn, schema-strict, and abstention tool-calling dialogues
     converted from ToolACE bracket syntax into native Orrery Hermes `<tool_call>` (16/17) & `<tool_response>` (18/19).
  8. `allenai/tulu-3-sft-mixture` (ODC-BY): high-signal IF/negative-constraint/multi-turn general instruct slice.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ID_IM_START = 4
ID_IM_END = 5
ID_TOOL_CALL = 16
ID_TOOL_CALL_END = 17
ID_TOOL_RESPONSE = 18
ID_TOOL_RESPONSE_END = 19
ID_THINK = 20
ID_THINK_END = 21

BOILERPLATE_RE = re.compile(
    r"(?i)(as an ai language model|i am an ai developed by|developed by openai|developed by anthropic|"
    r"i am chatgpt|i am claude|i am llama|i am qwen|i don't have personal feelings|"
    r"as of my knowledge cutoff|cannot browse the internet)"
)
THINK_BLOCK_RE = re.compile(r"<think>\s*(.*?)\s*</think>\s*(.*)", re.DOTALL)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _seg(text: str = "", special_id: int | None = None, supervised: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"text": text, "supervised": bool(supervised)}
    if special_id is not None:
        out["special_id"] = int(special_id)
    return out


def _plain_doc(text: str, source: str) -> dict[str, Any]:
    """Plain annealing document (no chat role headers; outer <|file_sep|> + <eos> added by shard builder)."""
    return {"segments": [_seg(text, None, supervised=True)], "meta": {"source": source}}


def _chat_v1_row(
    turns: list[tuple[str, str]],
    *,
    source: str,
    assistant_think: dict[int, str] | None = None,
    assistant_calls: dict[int, list[dict[str, Any]]] | None = None,
) -> dict[str, Any] | None:
    """Build canonical Orrery runtime format v1 `segments` row matching `formats.CHAT_TEMPLATE_JINJA`."""
    segs: list[dict[str, Any]] = []
    has_sup = False
    idx = 0
    n = len(turns)
    while idx < n:
        role, content = turns[idx]
        if role == "tool":
            segs.append(_seg("", ID_IM_START, False))
            segs.append(_seg("user", None, False))
            while idx < n and turns[idx][0] == "tool":
                t_body = turns[idx][1].strip()
                if t_body:
                    segs.append(_seg("\n", None, False))
                    segs.append(_seg("", ID_TOOL_RESPONSE, False))
                    segs.append(_seg("\n" + t_body + "\n", None, False))
                    segs.append(_seg("", ID_TOOL_RESPONSE_END, False))
                idx += 1
            segs.append(_seg("", ID_IM_END, False))
            segs.append(_seg("\n", None, False))
            continue

        if role in ("system", "user"):
            body = content.strip()
            if body:
                segs.append(_seg("", ID_IM_START, False))
                segs.append(_seg(f"{role}\n", None, False))
                segs.append(_seg(body, None, False))
                segs.append(_seg("", ID_IM_END, False))
                segs.append(_seg("\n", None, False))
            idx += 1
            continue

        if role == "assistant":
            think_txt = (assistant_think or {}).get(idx, "").strip()
            calls = (assistant_calls or {}).get(idx) or []
            body = content.strip()
            if not body and not calls:
                idx += 1
                continue
            has_sup = True
            segs.append(_seg("", ID_IM_START, False))
            segs.append(_seg("assistant\n", None, False))
            if think_txt:
                segs.append(_seg("", ID_THINK, True))
                segs.append(_seg("\n" + think_txt + "\n", None, True))
                segs.append(_seg("", ID_THINK_END, True))
                segs.append(_seg("\n", None, True))
            if body:
                segs.append(_seg(body + ("\n" if calls else ""), None, True))
            for ci, call_obj in enumerate(calls):
                if ci > 0:
                    segs.append(_seg("\n", None, True))
                call_json = json.dumps(call_obj, ensure_ascii=False)
                segs.append(_seg("", ID_TOOL_CALL, True))
                segs.append(_seg("\n" + call_json + "\n", None, True))
                segs.append(_seg("", ID_TOOL_CALL_END, True))
            segs.append(_seg("", ID_IM_END, True))
            segs.append(_seg("\n", None, False))
            idx += 1
            continue

        idx += 1

    if not has_sup:
        return None
    return {"segments": segs, "meta": {"source": source}}


def _stream_hf_file(repo_id: str, rel: str, cache_dir: Path) -> str:
    """Stream-download one HF dataset file via stdlib urllib with explicit timeout & progress logging."""
    import urllib.request
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    url = hf_hub_url(repo_id=repo_id, filename=rel, repo_type="dataset")
    headers = dict(build_hf_headers())
    tmp_path = cache_dir / (hashlib.sha256(f"{repo_id}/{rel}".encode()).hexdigest()[:16] + "_" + Path(rel).name)
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                total = int(r.headers.get("Content-Length") or 0)
                got = 0
                next_log = 50 * 1024 * 1024
                with tmp_path.open("wb") as out_f:
                    while True:
                        chunk = r.read(1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        got += len(chunk)
                        if got >= next_log:
                            tot_s = f"/{total/1e6:.0f}MB" if total else ""
                            print(f"  [dl] {repo_id}:{Path(rel).name} {got/1e6:.0f}MB{tot_s}", flush=True)
                            next_log += 50 * 1024 * 1024
            return str(tmp_path)
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            if attempt == 3:
                raise
            print(f"  [dl-retry {attempt}/3] {repo_id}:{rel}: {exc}", flush=True)
            time.sleep(2 * attempt)
    return str(tmp_path)


def _remove_cached_file(local_path: str | Path) -> None:
    """Remove downloaded blob/symlink in temp cache so `D:` stays bounded."""
    try:
        p = Path(local_path)
        target = p.resolve() if p.is_symlink() else p
        if p.exists() or p.is_symlink():
            p.unlink(missing_ok=True)
        if target != p and target.exists():
            target.unlink(missing_ok=True)
    except OSError:
        pass


def _parse_toolace_calls(raw: str) -> list[dict[str, Any]] | None:
    """Parse ToolACE `[Func A(x=1, y="z"), FuncB()]` assistant turn into Hermes `{"name", "arguments"}` dicts."""
    s = raw.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    inner = s[1:-1].strip()
    if not inner:
        return None

    # ToolACE function names sometimes contain spaces or hyphens (e.g., `Market Trends API(...)`).
    # Map top-level call heads before `(` to safe placeholder identifiers, parse with Python AST, then restore names.
    name_map: dict[str, str] = {}
    out_chars: list[str] = []
    i = 0
    n = len(inner)
    depth = 0
    in_str: str | None = None
    esc = False
    seg_start = 0

    def _rewrite_call_prefix(prefix: str) -> str:
        m = re.match(r"^(\s*,?\s*)([^(\[,]+?)\s*$", prefix)
        if not m:
            return prefix
        lead, raw_name = m.group(1), m.group(2).strip()
        if not raw_name:
            return prefix
        placeholder = f"__fn_{len(name_map)}__"
        name_map[placeholder] = raw_name
        return lead + placeholder

    rebuilt = []
    while i < n:
        ch = inner[i]
        if in_str is not None:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ("'", '"'):
            in_str = ch
            i += 1
            continue
        if ch == "(" and depth == 0:
            prefix = inner[seg_start:i]
            rebuilt.append(_rewrite_call_prefix(prefix))
            rebuilt.append("(")
            seg_start = i + 1
            depth += 1
            i += 1
            continue
        if ch in ("(", "[", "{"):
            depth += 1
        elif ch in (")", "]", "}"):
            depth = max(0, depth - 1)
            if ch == ")" and depth == 0:
                rebuilt.append(inner[seg_start : i + 1])
                seg_start = i + 1
        i += 1
    rebuilt.append(inner[seg_start:])
    candidate = "[" + "".join(rebuilt) + "]"
    try:
        tree = ast.parse(candidate, mode="eval")
    except SyntaxError:
        return None
    if not isinstance(tree.body, ast.List) or not tree.body.elts:
        return None

    def _eval_toolace_val(node: ast.AST) -> Any:
        if isinstance(node, ast.Name) and node.id in ("true", "false", "null"):
            return {"true": True, "false": False, "null": None}[node.id]
        if isinstance(node, ast.List):
            return [_eval_toolace_val(e) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(_eval_toolace_val(e) for e in node.elts)
        if isinstance(node, ast.Dict):
            return {_eval_toolace_val(k): _eval_toolace_val(v) for k, v in zip(node.keys, node.values)}
        return ast.literal_eval(node)

    calls: list[dict[str, Any]] = []
    for elt in tree.body.elts:
        if not isinstance(elt, ast.Call) or not isinstance(elt.func, ast.Name):
            return None
        fn_name = name_map.get(elt.func.id, elt.func.id)
        if elt.args:
            return None
        args_dict: dict[str, Any] = {}
        for kw in elt.keywords:
            if kw.arg is None:
                return None
            try:
                args_dict[kw.arg] = _eval_toolace_val(kw.value)
            except Exception:
                return None
        calls.append({"name": fn_name, "arguments": args_dict})
    return calls or None


def _rewrite_toolace_system(sys_text: str) -> str | None:
    """Adapt ToolACE's system prompt to Orrery's native Hermes `<tool_call>` convention (never truncates JSON mid-object)."""
    s = sys_text.strip()
    if not s:
        return ""
    s = re.sub(
        r"The output MUST strictly adhere to the following format.*?(?=Here is a list of functions|$)",
        'For each function call, return a JSON object within <tool_call></tool_call> XML tags:\n'
        '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>\n'
        "You may emit multiple <tool_call> blocks in one turn for parallel calls. "
        "If no function applies or required parameters are missing, explain clearly without calling a tool.\n\n",
        s,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if len(s) > 6000:
        return None
    return s


def _openai_tool_from_toolace(item: Any) -> dict[str, Any] | None:
    """Convert one ToolACE function object into the OpenAI format the v1 chat template serializes."""
    if not isinstance(item, dict):
        return None
    if item.get("type") == "function" and isinstance(item.get("function"), dict):
        fn = dict(item["function"])
        if not isinstance(fn.get("name"), str) or not fn["name"].strip():
            return None
        return {"type": "function", "function": fn}
    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    params = item.get("parameters") or item.get("arguments") or {"type": "object", "properties": {}}
    if isinstance(params, dict) and params.get("type") == "dict":
        params = {**params, "type": "object"}
    fn: dict[str, Any] = {"name": name.strip(), "parameters": params}
    if isinstance(item.get("description"), str):
        fn["description"] = item["description"]
    return {"type": "function", "function": fn}


def extract_toolace_tools(sys_text: str) -> tuple[str, list[dict[str, Any]] | None]:
    """Pull ToolACE's function list out of the system prompt and return ``(system_without_list, tools)``."""
    marker = "Here is a list of functions in JSON format that you can invoke"
    idx = sys_text.lower().find(marker.lower())
    if idx < 0:
        return sys_text, None
    rest = sys_text[idx + len(marker) :]
    start = rest.find("[")
    if start < 0:
        return sys_text, None
    decoder = json.JSONDecoder()
    try:
        parsed, end = decoder.raw_decode(rest[start:])
    except json.JSONDecodeError:
        return sys_text, None
    if not isinstance(parsed, list) or not parsed:
        return sys_text, None
    tools: list[dict[str, Any]] = []
    for item in parsed:
        converted = _openai_tool_from_toolace(item)
        if converted is None:
            return sys_text, None
        tools.append(converted)
    prefix = sys_text[:idx].rstrip()
    suffix = rest[start + end :].strip()
    cleaned = prefix if not suffix else (prefix + "\n" + suffix).strip()
    return cleaned, tools


def fetch_finemath(out_path: Path, cache_dir: Path, max_rows: int = 45000, max_shards: int = 2) -> dict[str, Any]:
    api = HfApi()
    repo_id = "HuggingFaceTB/finemath"
    files = sorted(
        f.rfilename
        for f in (api.dataset_info(repo_id).siblings or [])
        if f.rfilename.startswith("finemath-4plus/") and f.rfilename.endswith(".parquet")
    )[:max_shards]
    kept = 0
    seen = 0
    chars = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rel in files:
            if kept >= max_rows:
                break
            lp = _stream_hf_file(repo_id, rel, cache_dir)
            try:
                pf = pq.ParquetFile(lp)
                for batch in pf.iter_batches(batch_size=2048, columns=["text", "int_score"]):
                    texts = batch.column(0).to_pylist()
                    scores = batch.column(1).to_pylist()
                    for txt, sc in zip(texts, scores):
                        if kept >= max_rows:
                            break
                        seen += 1
                        if not isinstance(txt, str):
                            continue
                        t = txt.strip()
                        if (sc is not None and int(sc) < 4) or not (350 <= len(t) <= 13000):
                            continue
                        fh.write(json.dumps(_plain_doc(t, "finemath_4plus"), ensure_ascii=False, separators=(",", ":")) + "\n")
                        kept += 1
                        chars += len(t)
            finally:
                _remove_cached_file(lp)
    return {"dataset": repo_id, "license": "odc-by", "seen": seen, "kept": kept, "chars": chars, "file": out_path.name}


def fetch_openmath2(out_path: Path, cache_dir: Path, max_rows: int = 80000, max_shards: int = 2) -> dict[str, Any]:
    api = HfApi()
    repo_id = "nvidia/OpenMathInstruct-2"
    files = sorted(
        f.rfilename
        for f in (api.dataset_info(repo_id).siblings or [])
        if f.rfilename.startswith("data/train-") and f.rfilename.endswith(".parquet")
    )[:max_shards]
    kept = 0
    seen = 0
    think_count = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rel in files:
            if kept >= max_rows:
                break
            lp = _stream_hf_file(repo_id, rel, cache_dir)
            try:
                pf = pq.ParquetFile(lp)
                for batch in pf.iter_batches(batch_size=2048, columns=["problem", "generated_solution", "expected_answer"]):
                    probs = batch.column(0).to_pylist()
                    sols = batch.column(1).to_pylist()
                    anss = batch.column(2).to_pylist()
                    for p, s, a in zip(probs, sols, anss):
                        if kept >= max_rows:
                            break
                        seen += 1
                        if not isinstance(p, str) or not isinstance(s, str):
                            continue
                        p, s = p.strip(), s.strip()
                        if not (30 <= len(p) <= 1500) or not (40 <= len(s) <= 2800):
                            continue
                        # Hybrid thinking: emit compact <think> on ~40% of multi-step solutions; direct reply on rest.
                        ans_str = str(a).strip() if a is not None else ""
                        if len(s) >= 260 and ans_str and (kept % 5 in (0, 1)):
                            think_map = {1: s}
                            final_body = f"Therefore, the final answer is **{ans_str}**."
                            row = _chat_v1_row([("user", p), ("assistant", final_body)], source="openmath_instruct2", assistant_think=think_map)
                            think_count += 1
                        else:
                            row = _chat_v1_row([("user", p), ("assistant", s)], source="openmath_instruct2")
                        if row is not None:
                            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                            kept += 1
            finally:
                _remove_cached_file(lp)
    return {"dataset": repo_id, "license": "cc-by-4.0", "seen": seen, "kept": kept, "with_think": think_count, "file": out_path.name}


def fetch_openr1_math_compact(out_path: Path, cache_dir: Path, max_rows: int = 25000, max_shards: int = 4) -> dict[str, Any]:
    api = HfApi()
    repo_id = "open-r1/OpenR1-Math-220k"
    files = sorted(
        f.rfilename
        for f in (api.dataset_info(repo_id).siblings or [])
        if f.rfilename.startswith("data/train-") and f.rfilename.endswith(".parquet")
    )[:max_shards]
    if not files:
        files = sorted(
            f.rfilename
            for f in (api.dataset_info(repo_id).siblings or [])
            if f.rfilename.endswith(".parquet") and "default" in f.rfilename
        )[:max_shards]
    kept = 0
    seen = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rel in files:
            if kept >= max_rows:
                break
            lp = _stream_hf_file(repo_id, rel, cache_dir)
            try:
                pf = pq.ParquetFile(lp)
                cols = [c for c in ("problem", "generations", "correctness_math_verify", "solution", "answer") if c in pf.schema.names]
                for batch in pf.iter_batches(batch_size=1024, columns=cols):
                    d = batch.to_pydict()
                    nrows = len(d["problem"])
                    for i in range(nrows):
                        if kept >= max_rows:
                            break
                        seen += 1
                        prob = str(d["problem"][i] or "").strip()
                        if not (30 <= len(prob) <= 1500):
                            continue
                        gens = d.get("generations", [None] * nrows)[i] or []
                        ver = d.get("correctness_math_verify", [None] * nrows)[i] or []
                        chosen_think = None
                        chosen_ans = None
                        for idx_g, g in enumerate(gens):
                            if not ver or idx_g >= len(ver) or not bool(ver[idx_g]):
                                continue
                            if not isinstance(g, str):
                                continue
                            m = THINK_BLOCK_RE.search(g)
                            if not m:
                                continue
                            tk = m.group(1).strip()
                            ans = m.group(2).strip()
                            # Strictly compact reasoning budget for 1B (no 8K rambling loops!)
                            if 100 <= len(tk) <= 1400 and 20 <= len(ans) <= 1600:
                                chosen_think, chosen_ans = tk, ans
                                break
                        if chosen_think is None:
                            continue
                        row = _chat_v1_row(
                            [("user", prob), ("assistant", chosen_ans)],
                            source="openr1_math_compact",
                            assistant_think={1: chosen_think},
                        )
                        if row is not None:
                            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                            kept += 1
            finally:
                _remove_cached_file(lp)
    return {"dataset": repo_id, "license": "apache-2.0", "seen": seen, "kept": kept, "file": out_path.name}


def fetch_opencodereasoning_compact(out_path: Path, cache_dir: Path, max_rows: int = 25000, max_shards: int = 2) -> dict[str, Any]:
    api = HfApi()
    repo_id = "nvidia/OpenCodeReasoning"
    files = sorted(
        f.rfilename
        for f in (api.dataset_info(repo_id).siblings or [])
        if f.rfilename.startswith("split_0/") and f.rfilename.endswith(".parquet")
    )[:max_shards]
    kept = 0
    seen = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rel in files:
            if kept >= max_rows:
                break
            lp = _stream_hf_file(repo_id, rel, cache_dir)
            try:
                pf = pq.ParquetFile(lp)
                names = set(pf.schema.names)
                q_col = "input" if "input" in names else ("problem" if "problem" in names else None)
                a_col = "output" if "output" in names else ("solution" if "solution" in names else None)
                if not q_col or not a_col:
                    continue
                for batch in pf.iter_batches(batch_size=1024, columns=[q_col, a_col]):
                    qs = batch.column(0).to_pylist()
                    outs = batch.column(1).to_pylist()
                    for q, o in zip(qs, outs):
                        if kept >= max_rows:
                            break
                        seen += 1
                        if not isinstance(q, str) or not isinstance(o, str):
                            continue
                        q = q.strip()
                        if not (40 <= len(q) <= 2400):
                            continue
                        m = THINK_BLOCK_RE.search(o)
                        if not m:
                            continue
                        tk = m.group(1).strip()
                        ans = m.group(2).strip()
                        if not (120 <= len(tk) <= 1600) or not (40 <= len(ans) <= 3200):
                            continue
                        row = _chat_v1_row(
                            [("user", q), ("assistant", ans)],
                            source="opencodereasoning_compact",
                            assistant_think={1: tk},
                        )
                        if row is not None:
                            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                            kept += 1
            finally:
                _remove_cached_file(lp)
    return {"dataset": repo_id, "license": "cc-by-4.0", "seen": seen, "kept": kept, "file": out_path.name}


def fetch_smollm_edu_prose(out_path: Path, cache_dir: Path, max_rows: int = 75000) -> dict[str, Any]:
    api = HfApi()
    repo_id = "HuggingFaceTB/smollm-corpus"
    sibs = [f.rfilename for f in (api.dataset_info(repo_id).siblings or [])]
    cosmo = sorted(f for f in sibs if f.startswith("cosmopedia-v2/") and f.endswith(".parquet"))[:2]
    fw_edu = sorted(f for f in sibs if f.startswith("fineweb-edu-dedup/") and f.endswith(".parquet"))[:1]
    targets = [(f, max_rows // 2, "cosmopedia_v2") for f in cosmo[:1]] + [(f, max_rows // 2, "fineweb_edu_dedup") for f in fw_edu[:1]]
    kept = 0
    seen = 0
    chars = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rel, cap, tag in targets:
            got = 0
            lp = _stream_hf_file(repo_id, rel, cache_dir)
            try:
                pf = pq.ParquetFile(lp)
                for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
                    for txt in batch.column(0).to_pylist():
                        if got >= cap:
                            break
                        seen += 1
                        if not isinstance(txt, str):
                            continue
                        t = txt.strip()
                        if not (450 <= len(t) <= 11000):
                            continue
                        if BOILERPLATE_RE.search(t):
                            continue
                        fh.write(json.dumps(_plain_doc(t, tag), ensure_ascii=False, separators=(",", ":")) + "\n")
                        got += 1
                        kept += 1
                        chars += len(t)
                    if got >= cap:
                        break
            finally:
                _remove_cached_file(lp)
    return {"dataset": repo_id, "license": "odc-by", "seen": seen, "kept": kept, "chars": chars, "file": out_path.name}


def fetch_gretel_sql(out_path: Path, cache_dir: Path) -> dict[str, Any]:
    repo_id = "gretelai/synthetic_text_to_sql"
    rel = "synthetic_text_to_sql_train.snappy.parquet"
    lp = _stream_hf_file(repo_id, rel, cache_dir)
    kept = 0
    seen = 0
    try:
        pf = pq.ParquetFile(lp)
        with out_path.open("w", encoding="utf-8", newline="\n") as fh:
            for batch in pf.iter_batches(batch_size=2048, columns=["sql_prompt", "sql_context", "sql", "sql_explanation", "domain"]):
                d = batch.to_pydict()
                for i in range(len(d["sql_prompt"])):
                    seen += 1
                    prompt = str(d["sql_prompt"][i] or "").strip()
                    ctx = str(d["sql_context"][i] or "").strip()
                    sql = str(d["sql"][i] or "").strip()
                    expl = str(d["sql_explanation"][i] or "").strip()
                    if not prompt or not ctx or not sql:
                        continue
                    user_msg = f"Given the SQL schema:\n```sql\n{ctx}\n```\n\nWrite a SQL query to answer: {prompt}"
                    ans_msg = f"```sql\n{sql}\n```" + (f"\n\n{expl}" if expl else "")
                    row = _chat_v1_row([("user", user_msg), ("assistant", ans_msg)], source="gretel_text_to_sql")
                    if row is not None:
                        fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                        kept += 1
    finally:
        _remove_cached_file(lp)
    return {"dataset": repo_id, "license": "apache-2.0", "seen": seen, "kept": kept, "file": out_path.name}


def fetch_toolace(out_path: Path, cache_dir: Path) -> dict[str, Any]:
    repo_id = "Team-ACE/ToolACE"
    lp = _stream_hf_file(repo_id, "data.json", cache_dir)
    kept = 0
    seen = 0
    parallel_turns = 0
    tool_turns = 0
    try:
        raw_data = json.loads(Path(lp).read_text(encoding="utf-8"))
        with out_path.open("w", encoding="utf-8", newline="\n") as fh:
            for item in raw_data:
                seen += 1
                sys_txt = _rewrite_toolace_system(str(item.get("system") or ""))
                if sys_txt is None:
                    continue
                sys_txt, ace_tools = extract_toolace_tools(sys_txt)
                convs = item.get("conversations") or []
                if not isinstance(convs, list) or len(convs) < 2:
                    continue
                turns: list[tuple[str, str]] = []
                if sys_txt:
                    turns.append(("system", sys_txt))
                calls_map: dict[int, list[dict[str, Any]]] = {}
                valid = True
                for c in convs:
                    frm = str(c.get("from") or "").lower().strip()
                    val = str(c.get("value") or "").strip()
                    if not val:
                        continue
                    if frm in ("user", "human"):
                        turns.append(("user", val[:2600]))
                    elif frm == "tool":
                        turns.append(("tool", val[:2400]))
                    elif frm in ("assistant", "gpt"):
                        if BOILERPLATE_RE.search(val):
                            valid = False
                            break
                        parsed = _parse_toolace_calls(val)
                        if parsed:
                            turn_idx = len(turns)
                            turns.append(("assistant", ""))
                            calls_map[turn_idx] = parsed
                            tool_turns += 1
                            if len(parsed) >= 2:
                                parallel_turns += 1
                        else:
                            # If assistant starts with `[` and looks like unparsed call syntax, drop row cleanly.
                            if val.startswith("[") and val.endswith("]") and "(" in val and ")" in val:
                                valid = False
                                break
                            turns.append(("assistant", val[:2600]))
                if not valid:
                    continue
                row = _chat_v1_row(turns, source="toolace_parallel_mcp", assistant_calls=calls_map)
                if row is not None:
                    if ace_tools:
                        row["tools"] = ace_tools
                    fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    kept += 1
    finally:
        _remove_cached_file(lp)
    return {
        "dataset": repo_id,
        "license": "apache-2.0",
        "seen": seen,
        "kept": kept,
        "tool_turns": tool_turns,
        "parallel_tool_turns": parallel_turns,
        "file": out_path.name,
    }


def fetch_tulu3_if_general(out_path: Path, cache_dir: Path, max_rows: int = 45000, max_shards: int = 2) -> dict[str, Any]:
    api = HfApi()
    repo_id = "allenai/tulu-3-sft-mixture"
    files = sorted(
        f.rfilename
        for f in (api.dataset_info(repo_id).siblings or [])
        if f.rfilename.startswith("data/train-") and f.rfilename.endswith(".parquet")
    )[:max_shards]
    kept = 0
    seen = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rel in files:
            if kept >= max_rows:
                break
            lp = _stream_hf_file(repo_id, rel, cache_dir)
            try:
                pf = pq.ParquetFile(lp)
                for batch in pf.iter_batches(batch_size=2048, columns=["messages", "source"]):
                    msgs_col = batch.column(0).to_pylist()
                    src_col = batch.column(1).to_pylist()
                    for msgs, src in zip(msgs_col, src_col):
                        if kept >= max_rows:
                            break
                        seen += 1
                        if not isinstance(msgs, list) or len(msgs) < 2:
                            continue
                        turns: list[tuple[str, str]] = []
                        total_c = 0
                        bad = False
                        for m in msgs:
                            role = str(m.get("role") or "").lower().strip()
                            content = str(m.get("content") or "").strip()
                            if role not in ("system", "user", "assistant") or not content:
                                bad = True
                                break
                            if role == "assistant" and (BOILERPLATE_RE.search(content) or len(content) > 2800):
                                bad = True
                                break
                            total_c += len(content)
                            turns.append((role, content))
                        if bad or not (80 <= total_c <= 7500):
                            continue
                        if not any(r == "assistant" for r, _ in turns):
                            continue
                        row = _chat_v1_row(turns, source=f"tulu3:{str(src or 'mix')[:40]}")
                        if row is not None:
                            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                            kept += 1
            finally:
                _remove_cached_file(lp)
    return {"dataset": repo_id, "license": "odc-by", "seen": seen, "kept": kept, "file": out_path.name}


def main() -> int:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    ap = argparse.ArgumentParser(description="Fetch & normalize Stage 2 v3 permissive HF datasets (ChatML v1).")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path(tempfile.gettempdir()) / "orrery_stage2_v3_tmp")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4, help="Parallel dataset download/convert workers")
    ap.add_argument("--skip-existing", action="store_true", help="Skip jobs whose non-empty output JSONL already exists")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    s = float(args.scale)
    jobs = [
        ("gretel_text_to_sql", "gretel_text_to_sql_v1.jsonl", lambda: fetch_gretel_sql(args.out_dir / "gretel_text_to_sql_v1.jsonl", args.cache_dir)),
        ("toolace_parallel_mcp", "toolace_parallel_mcp_v1.jsonl", lambda: fetch_toolace(args.out_dir / "toolace_parallel_mcp_v1.jsonl", args.cache_dir)),
        ("finemath_4plus", "finemath_4plus_anneal.jsonl", lambda: fetch_finemath(args.out_dir / "finemath_4plus_anneal.jsonl", args.cache_dir, max_rows=max(100, int(45000 * s)), max_shards=1)),
        ("openmath_instruct2", "openmath_instruct2_v1.jsonl", lambda: fetch_openmath2(args.out_dir / "openmath_instruct2_v1.jsonl", args.cache_dir, max_rows=max(100, int(80000 * s)), max_shards=1)),
        ("openr1_math_compact", "openr1_math_compact_think.jsonl", lambda: fetch_openr1_math_compact(args.out_dir / "openr1_math_compact_think.jsonl", args.cache_dir, max_rows=max(100, int(25000 * s)), max_shards=2)),
        ("opencodereasoning_compact", "opencodereasoning_compact_think.jsonl", lambda: fetch_opencodereasoning_compact(args.out_dir / "opencodereasoning_compact_think.jsonl", args.cache_dir, max_rows=max(100, int(25000 * s)), max_shards=1)),
        ("smollm_edu_prose", "smollm_edu_prose_anneal.jsonl", lambda: fetch_smollm_edu_prose(args.out_dir / "smollm_edu_prose_anneal.jsonl", args.cache_dir, max_rows=max(100, int(75000 * s)))),
        ("tulu3_if_general", "tulu3_if_general_v1.jsonl", lambda: fetch_tulu3_if_general(args.out_dir / "tulu3_if_general_v1.jsonl", args.cache_dir, max_rows=max(100, int(45000 * s)), max_shards=1)),
    ]
    manifest: dict[str, Any] = {
        "schema": "orrery-stage2-v3-upgrades-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "chat_format": "orrery-runtime-v1",
        "sources": {},
    }
    pending = []
    for name, fname, fn in jobs:
        fp = args.out_dir / fname
        if args.skip_existing and fp.is_file() and fp.stat().st_size > 1024:
            kept = sum(1 for _ in fp.open("r", encoding="utf-8", errors="replace"))
            manifest["sources"][name] = {
                "file": fname,
                "kept": kept,
                "size_bytes": fp.stat().st_size,
                "sha256": _sha256_file(fp),
                "reused_existing": True,
            }
            print(f"[stage2-v3] Reused existing {name}: kept={kept:,} size={fp.stat().st_size/1e6:.1f} MB", flush=True)
        else:
            pending.append((name, fname, fn))

    def _run_one(name: str, fname: str, fn: Any) -> tuple[str, dict[str, Any]]:
        jt0 = time.time()
        print(f"[stage2-v3] Starting {name} ...", flush=True)
        res = fn()
        fp = args.out_dir / fname
        res["size_bytes"] = fp.stat().st_size
        res["sha256"] = _sha256_file(fp)
        res["wall_seconds"] = round(time.time() - jt0, 2)
        print(f"[stage2-v3] Done {name}: kept={res['kept']:,} size={res['size_bytes']/1e6:.1f} MB ({res['wall_seconds']}s)", flush=True)
        return name, res

    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = [ex.submit(_run_one, name, fname, fn) for name, fname, fn in pending]
        for fut in as_completed(futs):
            name, res = fut.result()
            manifest["sources"][name] = res

    manifest["wall_seconds"] = round(time.time() - t0, 2)
    mpath = args.out_dir / "V3-UPGRADES-MANIFEST.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[stage2-v3] Wrote {mpath} in {manifest['wall_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
