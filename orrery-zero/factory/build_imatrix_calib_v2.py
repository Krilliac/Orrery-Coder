r"""Build augmented Stage 3E llama-imatrix calibration corpus (NariQ-aware 8K multi-file + Hermes + think + FIM).

Addresses the NariQ finding that short-text calibration degrades low-bit long-horizon tool calling
and multi-file code context:
  - Keeps 100% of the base imatrix calibration corpus untouched
  - Appends balanced authentic multi-file <|file_sep|> blocks decoded from a repo shard (bounded direct read, no mmap)
  - Appends cleaned Hermes <tool_call>/<tool_response>, unavailable-tool refusals, JSON grounding,
    closed-<think> reasoning traces, systems/polyglot code, and FIM boundary blocks.
"""
from __future__ import annotations

import argparse
import array
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

ID_MAP: dict[int, str] = {
    2: "<eos>",
    4: "<|im_start|>",
    5: "<|im_end|>",
    10: "<|fim_prefix|>",
    11: "<|fim_suffix|>",
    12: "<|fim_middle|>",
    15: "<|file_sep|>",
    16: "<tool_call>",
    17: "</tool_call>",
    18: "<tool_response>",
    19: "</tool_response>",
    20: "<think>",
    21: "</think>",
}

DEFAULT_PER_CAT_CAP: dict[str, int] = {
    "agent_multiturn_subagent_hermes": 80,
    "hermes_tool_use_multiturn": 60,
    "tool_response_json_grounding": 60,
    "unavailable_tool_refusal": 50,
    "prompt_injection_and_security": 50,
    "strict_format_concise_stopping": 40,
    "verified_closed_think_math_cs": 50,
    "verified_closed_think_algo_sys": 50,
    "systems_rust_cpp_bash_exact": 50,
    "polyglot_systems_and_app_code": 50,
    "code_review_subtle_bugs": 50,
    "advanced_code_review_pairs": 50,
    "natural_orrery_chat_identity": 40,
}


def render_segments(segs: Sequence[Mapping[str, Any]]) -> str:
    parts: list[str] = []
    for s in segs:
        if "special_id" in s:
            parts.append(ID_MAP.get(int(s["special_id"]), ""))
        else:
            parts.append(str(s.get("text", "")))
    return "".join(parts).strip()


def load_real_multifile_blocks(
    repo_shard: Path | None,
    tokenizer_json: Path | None,
    *,
    limit: int = 90,
    read_bytes: int = 2_000_000,
    eos_id: int = 2,
    file_sep_id: int = 15,
) -> list[str]:
    if not repo_shard or not tokenizer_json or not repo_shard.is_file() or not tokenizer_json.is_file():
        return []
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_json))
    # Bounded direct read (never mmap multi-GB files while live training runs)
    with repo_shard.open("rb") as f:
        raw = f.read(read_bytes)
    ids = array.array("H")
    ids.frombytes(raw[: (len(raw) // 2) * 2])

    blocks: list[str] = []
    cur: list[int] = []
    for tid in ids:
        if tid == eos_id:
            if 1024 <= len(cur) <= 4096 and cur.count(file_sep_id) >= 1:
                txt = tok.decode(cur, skip_special_tokens=False).strip()
                if "<|file_sep|>" in txt and txt.count("--- FILE:") >= 2:
                    blocks.append(txt + "<eos>")
                    if len(blocks) >= limit:
                        break
            cur = []
        else:
            cur.append(int(tid))
    return blocks


def build_imatrix_calib_v2(
    *,
    base_calib: Path,
    out_calib: Path,
    sft_files: Sequence[Path] = (),
    fim_file: Path | None = None,
    repo_shard: Path | None = None,
    tokenizer_json: Path | None = None,
    multifile_limit: int = 90,
    fim_limit: int = 60,
    per_cat_cap: Mapping[str, int] = DEFAULT_PER_CAT_CAP,
) -> dict[str, Any]:
    if not base_calib.is_file():
        raise FileNotFoundError(f"Missing base calibration file: {base_calib}")
    base_txt = base_calib.read_text(encoding="utf-8", errors="replace")
    extra_blocks: list[str] = []
    taken: Counter[str] = Counter()

    for sf in sft_files:
        if not sf.is_file():
            continue
        with sf.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                cat = str((r.get("meta") or {}).get("category") or "")
                cap = int(per_cat_cap.get(cat, 0))
                if cap > 0 and taken[cat] < cap:
                    extra_blocks.append(render_segments(r["segments"]))
                    taken[cat] += 1

    for mb in load_real_multifile_blocks(repo_shard, tokenizer_json, limit=multifile_limit):
        extra_blocks.append(mb)
        taken["repo_4k_fim_real_multifile"] += 1

    if fim_file and fim_file.is_file():
        with fim_file.open("r", encoding="utf-8") as f:
            for line in f:
                if taken["fim_boundary_clean_middle"] >= fim_limit:
                    break
                if not line.strip():
                    continue
                r = json.loads(line)
                extra_blocks.append(
                    f"<|file_sep|>{r.get('filename', 'main.py')}\n"
                    f"<|fim_prefix|>{r['prefix']}<|fim_suffix|>{r['suffix']}<|fim_middle|>{r['middle']}<eos>"
                )
                taken["fim_boundary_clean_middle"] += 1

    full_txt = base_txt.rstrip() + ("\n\n" + "\n\n".join(extra_blocks) if extra_blocks else "") + "\n"
    out_calib.parent.mkdir(parents=True, exist_ok=True)
    out_calib.write_text(full_txt, encoding="utf-8", newline="\n")

    counts = {
        tok: full_txt.count(tok)
        for tok in ("<tool_call>", "<tool_response>", "<think>", "<|fim_prefix|>", "<|file_sep|>", "<|im_start|>")
    }
    return {
        "out_path": str(out_calib),
        "total_chars": len(full_txt),
        "added_chars": len(full_txt) - len(base_txt),
        "added_blocks": int(sum(taken.values())),
        "added_by_category": dict(sorted(taken.items())),
        "special_counts": counts,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-calib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sft-file", type=Path, action="append", default=[])
    ap.add_argument("--fim-file", type=Path, default=None)
    ap.add_argument("--repo-shard", type=Path, default=None)
    ap.add_argument("--tokenizer-json", type=Path, default=None)
    ap.add_argument("--multifile-limit", type=int, default=90)
    ap.add_argument("--fim-limit", type=int, default=60)
    ns = ap.parse_args(argv)
    summary = build_imatrix_calib_v2(
        base_calib=ns.base_calib,
        out_calib=ns.out,
        sft_files=ns.sft_file,
        fim_file=ns.fim_file,
        repo_shard=ns.repo_shard,
        tokenizer_json=ns.tokenizer_json,
        multifile_limit=ns.multifile_limit,
        fim_limit=ns.fim_limit,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
