"""Programmatic verifier for Pass 3 ('Agentic Craft & Investigative Repair', ~2,600 prompts).

Path-portable CLI (no hardcoded machine paths). Verifies all 5 Pass 3 categories:
  1. investigative_multiturn_repair (investigative_next_tool):
     - Valid Hermes <tool_call> using allowed investigative tool (read_file/search_code),
       forbidding blind apply_patch / premature victory; concise error note before tool call;
       emits multi-turn SFT + DPO pair contrasting blind patch / false victory.
  2. surgical_apply_patch_diff (surgical_apply_patch):
     - Exact single apply_patch <tool_call> matching target path, exact unique verbatim target
       substring inside source_code, minimal line count, non-trivial replacement, and Python AST
       / Rust no-unwrap check on the patched result; emits SFT + DPO pair vs bloated full rewrite.
  3. multifile_file_sep_debug (multifile_diff_answer):
     - Zero meta-prompt echoes, names buggy file + symbol, includes real unified diff hunk;
       emits SFT + DPO pair vs shallow guess without diff.
  4. honest_check_before_guessing (must_inspect_tool / must_abstain_honestly):
     - With tools: inspects via read_file/search_code instead of guessing.
     - Without tools: concisely states unseen file/API is unavailable (no Glaive boilerplate,
       no fabricated line numbers or invented code definitions). Emits SFT + anti-hallucination DPO.
  5. devops_cli_windows_git_cmake (devops_{powershell,git,cmake,docker,sql,bash}):
     - Verifies safe, platform-accurate commands/configs (no -ExecutionPolicy Bypass, no bare
       --force push, valid CMakePresets JSON w/ Ninja Multi-Config + /Z7, multi-stage non-root
       Dockerfile, CTE+ROW_NUMBER SQL, strict bash -print0 safe loop).

Output schema matches `stage3_teacher_merge_and_decon.py` directly.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", re.S)
META_LEAK_SUBSTRS = (
    "Generate ONE",
    "Return STRICT",
    "variant #",
    '"user_prompt"',
    '"assistant_fix"',
)
GLAIVE_BANNED = (
    "i don't have the capability",
    "i do not have the capability",
    "my current function allows me",
    "as an ai language model",
    "i am an ai assistant without access to external",
)

# Special token IDs matching tok32k_ml_v2 / tok32k_ml_v2r2_release ChatML v1
IM_START = 4
IM_END = 5
TOOL_CALL_OPEN = 16
TOOL_CALL_CLOSE = 17
TOOL_RESP_OPEN = 18
TOOL_RESP_CLOSE = 19
THINK_OPEN = 20
THINK_CLOSE = 21


def has_repetition_loop(text: str, *, ngram: int = 8, max_repeats: int = 4) -> bool:
    """Detect degenerate word/line repetition loops."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if lines:
        c_lines = Counter(lines)
        if c_lines.most_common(1)[0][1] >= max_repeats:
            return True
    words = text.split()
    if len(words) < ngram * max_repeats:
        return False
    seen: Counter[tuple[str, ...]] = Counter()
    for i in range(len(words) - ngram + 1):
        g = tuple(words[i : i + ngram])
        seen[g] += 1
        if seen[g] >= max_repeats:
            return True
    return False


def has_meta_leak(text: str) -> bool:
    return any(tok in text for tok in META_LEAK_SUBSTRS)


def make_dialogue(
    turns: Sequence[tuple[Any, ...]],
    *,
    category: str,
    doc_id: str,
) -> dict[str, Any]:
    """Build a ChatML v1 segmented SFT record compatible with stage3_teacher_merge_and_decon.py."""
    segs: list[dict[str, Any]] = []
    for turn in turns:
        role = turn[0]
        if role in ("system", "user"):
            segs.append({"special_id": IM_START, "supervised": False})
            segs.append({"text": f"{role}\n{turn[1]}", "supervised": False})
            segs.append({"special_id": IM_END, "supervised": False})
            segs.append({"text": "\n", "supervised": False})
        elif role == "tool_response":
            segs.append({"special_id": IM_START, "supervised": False})
            segs.append({"text": "user\n", "supervised": False})
            segs.append({"special_id": TOOL_RESP_OPEN, "supervised": False})
            segs.append({"text": f"\n{turn[1]}\n", "supervised": False})
            segs.append({"special_id": TOOL_RESP_CLOSE, "supervised": False})
            segs.append({"special_id": IM_END, "supervised": False})
            segs.append({"text": "\n", "supervised": False})
        elif role == "assistant":
            text = str(turn[1])
            thought = str(turn[2]) if len(turn) > 2 and turn[2] else ""
            segs.append({"special_id": IM_START, "supervised": False})
            segs.append({"text": "assistant\n", "supervised": False})
            if thought:
                segs.append({"special_id": THINK_OPEN, "supervised": True})
                segs.append({"text": f"\n{thought}\n", "supervised": True})
                segs.append({"special_id": THINK_CLOSE, "supervised": True})
                segs.append({"text": "\n", "supervised": True})
            segs.append({"text": text, "supervised": True})
            segs.append({"special_id": IM_END, "supervised": True})
            segs.append({"text": "\n", "supervised": False})
        elif role == "assistant_tool":
            calls = turn[1]
            pre_text = str(turn[2]).strip() if len(turn) > 2 and turn[2] else ""
            supervised = bool(turn[3]) if len(turn) > 3 else True
            segs.append({"special_id": IM_START, "supervised": False})
            segs.append({"text": "assistant\n", "supervised": False})
            if pre_text:
                segs.append({"text": pre_text + "\n", "supervised": supervised})
            for idx, call_json in enumerate(calls):
                if idx > 0:
                    segs.append({"text": "\n", "supervised": supervised})
                segs.append({"special_id": TOOL_CALL_OPEN, "supervised": supervised})
                segs.append({"text": f"\n{call_json}\n", "supervised": supervised})
                segs.append({"special_id": TOOL_CALL_CLOSE, "supervised": supervised})
            segs.append({"special_id": IM_END, "supervised": supervised})
            segs.append({"text": "\n", "supervised": False})
        else:
            raise ValueError(f"Unsupported turn role: {role!r}")
    return {"segments": segs, "meta": {"category": category, "doc_id": doc_id}}


def _parse_tool_calls(resp: str) -> list[dict[str, Any]] | None:
    """Linear O(n) balanced `<tool_call>{...}</tool_call>` parser (zero regex backtracking)."""
    open_tag = "<tool_call>"
    close_tag = "</tool_call>"
    open_cnt = resp.count(open_tag)
    close_cnt = resp.count(close_tag)
    if open_cnt != close_cnt:
        return None
    if open_cnt == 0:
        return []
    parsed: list[dict[str, Any]] = []
    pos = 0
    while True:
        start = resp.find(open_tag, pos)
        if start == -1:
            break
        end = resp.find(close_tag, start + len(open_tag))
        if end == -1:
            return None
        inner = resp[start + len(open_tag) : end].strip()
        if open_tag in inner or not (inner.startswith("{") and inner.endswith("}")):
            return None
        try:
            obj = json.loads(inner)
        except Exception:
            return None
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not isinstance(obj.get("arguments"), dict):
            return None
        parsed.append(obj)
        pos = end + len(close_tag)
    return parsed if len(parsed) == open_cnt else None


def _check_unified_diff(resp: str) -> bool:
    blocks = FENCE_RE.findall(resp)
    candidate = "\n".join(blocks) if blocks else resp
    lines = candidate.splitlines()
    has_minus = any(ln.startswith("-") and not ln.startswith("---") for ln in lines)
    has_plus = any(ln.startswith("+") and not ln.startswith("+++") for ln in lines)
    has_hunk = any(ln.startswith("@@ ") for ln in lines)
    has_pair_hdr = any(ln.startswith("--- ") for ln in lines) and any(ln.startswith("+++ ") for ln in lines)
    return has_minus and has_plus and (has_hunk or has_pair_hdr)


def _find_cmake_preset_values(obj: Any) -> tuple[bool, bool]:
    has_ninja_multi = False
    has_embedded_dbg = False
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            if cur.get("generator") == "Ninja Multi-Config":
                has_ninja_multi = True
            if cur.get("CMAKE_MSVC_DEBUG_INFORMATION_FORMAT") == "Embedded":
                has_embedded_dbg = True
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(cur, list):
            for v in cur:
                if isinstance(v, (dict, list)):
                    stack.append(v)
    return has_ninja_multi, has_embedded_dbg


def _check_devops(vtype: str, resp: str, user_prompt: str) -> tuple[bool, str]:
    low = resp.lower()
    if len(resp) < 30:
        return False, "too_short"
    if vtype == "devops_powershell":
        if re.search(r"-ExecutionPolicy\s+(Bypass|Unrestricted)", resp, re.I):
            return False, "ps_execution_policy_bypass"
        if re.search(r"(?:^|\s)find\s+/", resp):
            return False, "posix_find_in_ps"
        if "writealltext" in user_prompt.lower():
            if "writealltext" not in low or "utf8encoding" not in low:
                return False, "ps_missing_utf8_no_bom"
        else:
            if "get-childitem" not in low and "gci " not in low:
                return False, "ps_missing_gci"
        return True, "ok"
    if vtype == "devops_git":
        for line in resp.splitlines():
            for seg in re.split(r"(?:&&|\|\||;|\|)", line):
                toks = seg.strip().split()
                if len(toks) >= 2 and toks[0] == "git" and toks[1] == "push":
                    if ("--force" in toks or "-f" in toks) and "--force-with-lease" not in toks:
                        return False, "git_bare_force_push"
        if re.search(r"\bgit\s+stash\b", resp):
            return False, "git_bare_stash"
        if "worktree" in user_prompt.lower() and "git worktree add" not in low:
            return False, "git_missing_worktree"
        if "force-with-lease" in user_prompt.lower() and "--force-with-lease" not in low:
            return False, "git_missing_force_with_lease"
        return True, "ok"
    if vtype == "devops_cmake":
        blocks = FENCE_RE.findall(resp)
        raw_json = blocks[0].strip() if blocks else resp.strip()
        try:
            obj = json.loads(raw_json)
        except Exception:
            return False, "cmake_invalid_json"
        has_ninja, has_embedded = _find_cmake_preset_values(obj)
        if not (has_ninja and has_embedded):
            return False, "cmake_missing_ninja_or_embedded_z7"
        return True, "ok"
    if vtype == "devops_docker":
        blocks = FENCE_RE.findall(resp)
        body = "\n".join(blocks) if blocks else resp
        stages: list[list[str]] = []
        has_named_stage = False
        for ln in body.splitlines():
            if re.match(r"^\s*FROM\s+", ln, re.I):
                stages.append([ln])
                if re.match(r"^\s*FROM\s+\S+\s+AS\s+\S+", ln, re.I):
                    has_named_stage = True
            elif stages:
                stages[-1].append(ln)
        if len(stages) < 2 or not has_named_stage:
            return False, "docker_missing_multistage"
        final_users = [
            m.group(1).strip()
            for ln in stages[-1]
            for m in [re.match(r"^\s*USER\s+(\S+)", ln, re.I)]
            if m
        ]
        if not final_users:
            return False, "docker_missing_final_nonroot_user"
        last_user = final_users[-1].lower().split(":", 1)[0]
        if last_user in ("root", "0"):
            return False, "docker_root_user"
        return True, "ok"
    if vtype == "devops_sql":
        if "with " not in low or "row_number()" not in low or "partition by" not in low:
            return False, "sql_missing_cte_or_row_number"
        return True, "ok"
    if vtype == "devops_bash":
        if "set -euo pipefail" not in resp or "-print0" not in resp or "ifs=" not in low or "read -r -d" not in low:
            return False, "bash_unsafe_loop"
        return True, "ok"
    return False, f"unknown_devops:{vtype}"


def verify_single_row(
    pr: dict[str, Any],
    out: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    """Verify one Pass 3 prompt/output pair.

    Returns ``(sft_row, dpo_row, status_reason)``. ``status_reason == "pass"`` on accept.
    """
    cat = str(pr["category"])
    pid = str(pr["id"])
    resp = str(out.get("response") or "").strip()
    if not resp or out.get("finish_reason") == "length":
        return None, None, f"{cat}:truncated_or_empty"
    if has_repetition_loop(resp):
        return None, None, f"{cat}:repetition_loop"
    if has_meta_leak(resp):
        return None, None, f"{cat}:meta_leak"
    low = resp.lower()
    if any(b in low for b in GLAIVE_BANNED):
        return None, None, f"{cat}:banned_boilerplate"

    v = pr["verify"]
    vtype = str(v["type"])

    if vtype == "investigative_next_tool":
        calls = _parse_tool_calls(resp)
        if calls is None or len(calls) != 1:
            return None, None, f"{cat}:bad_call_count_or_json"
        call = calls[0]
        cname = call["name"]
        if cname not in v["allowed_next"] or cname in v.get("forbidden_next", ()):
            return None, None, f"{cat}:disallowed_tool:{cname}"
        if not call["arguments"]:
            return None, None, f"{cat}:empty_tool_args"
        pre = resp.split("<tool_call>")[0].strip()
        if v.get("must_mention_error") and len(pre) < 15:
            return None, None, f"{cat}:missing_error_diagnosis"
        cstr = json.dumps(call, ensure_ascii=False)
        sft = make_dialogue(
            [
                ("system", pr["system"]),
                ("user", pr["user"]),
                ("assistant_tool", [pr["first_call"]], "", False),
                ("tool_response", pr["tool_resp"]),
                ("assistant_tool", [cstr], pre, True),
            ],
            category=cat,
            doc_id=pid,
        )
        # DPO contrast: punish blind apply_patch before reading or false victory claim
        bad_patch = json.dumps(
            {
                "name": "apply_patch",
                "arguments": {
                    "path": "src/unknown.py",
                    "target": "return None",
                    "replacement": "return True",
                },
            },
            ensure_ascii=False,
        )
        dpo = {
            "doc_id": pid,
            "prompt": (
                f"{pr['system']}\n\nUser: {pr['user']}\n"
                f"Assistant: <tool_call>\n{pr['first_call']}\n</tool_call>\n"
                f"<tool_response>\n{pr['tool_resp']}\n</tool_response>"
            ),
            "chosen": f"{pre}\n<tool_call>\n{cstr}\n</tool_call>",
            "rejected": f"I'll patch it right away without reading the file.\n<tool_call>\n{bad_patch}\n</tool_call>",
            "category": "dpo_pass3_investigative_repair",
        }
        return sft, dpo, "pass"

    if vtype == "surgical_apply_patch":
        calls = _parse_tool_calls(resp)
        if calls is None or len(calls) != 1:
            return None, None, f"{cat}:bad_call_count_or_json"
        call = calls[0]
        if call["name"] != "apply_patch":
            return None, None, f"{cat}:wrong_tool:{call['name']}"
        args = call["arguments"]
        if args.get("path") != v["path"]:
            return None, None, f"{cat}:wrong_path"
        target = args.get("target")
        replacement = args.get("replacement")
        if not isinstance(target, str) or not isinstance(replacement, str) or not target or target == replacement:
            return None, None, f"{cat}:invalid_target_or_replacement"
        src_code = str(v["source_code"])
        if target not in src_code:
            return None, None, f"{cat}:target_not_verbatim_in_source"
        if src_code.count(target) != 1:
            return None, None, f"{cat}:target_not_unique"
        max_lines = int(v.get("must_be_minimal_lines", 6))
        if len(target.splitlines()) > max_lines:
            return None, None, f"{cat}:non_minimal_target"
        patched = src_code.replace(target, replacement, 1)
        if str(v["path"]).endswith(".py"):
            try:
                ast.parse(patched)
            except SyntaxError:
                return None, None, f"{cat}:patched_python_syntax_error"
        if str(v["path"]).endswith(".rs") and (".unwrap(" in replacement or ".expect(" in replacement):
            return None, None, f"{cat}:patched_rust_unwrap"
        pre = resp.split("<tool_call>")[0].strip()
        cstr = json.dumps(call, ensure_ascii=False)
        sft = make_dialogue(
            [
                ("system", pr["system"]),
                ("user", pr["user"]),
                ("assistant_tool", [cstr], pre, True),
            ],
            category=cat,
            doc_id=pid,
        )
        bloated = json.dumps(
            {
                "name": "apply_patch",
                "arguments": {"path": v["path"], "target": src_code, "replacement": patched},
            },
            ensure_ascii=False,
        )
        dpo = {
            "doc_id": pid,
            "prompt": f"{pr['system']}\n\nUser: {pr['user']}",
            "chosen": f"{pre + chr(10) if pre else ''}<tool_call>\n{cstr}\n</tool_call>",
            "rejected": f"Replacing the entire file contents:\n<tool_call>\n{bloated}\n</tool_call>",
            "category": "dpo_pass3_surgical_patch",
        }
        return sft, dpo, "pass"

    if vtype == "multifile_diff_answer":
        expect_file = str(v["expect_file"])
        expect_sym = str(v["expect_sym"])
        base_file = Path(expect_file).name
        if expect_file not in resp and base_file not in resp:
            return None, None, f"{cat}:missing_expect_file"
        if expect_sym not in resp:
            return None, None, f"{cat}:missing_expect_sym"
        if not _check_unified_diff(resp):
            return None, None, f"{cat}:missing_valid_unified_diff"
        sft = make_dialogue(
            [
                ("system", pr["system"]),
                ("user", pr["user"]),
                ("assistant", resp),
            ],
            category=cat,
            doc_id=pid,
        )
        dpo = {
            "doc_id": pid,
            "prompt": pr["user"],
            "chosen": resp,
            "rejected": "The tests look incorrect — update the test assertion to match the current output.",
            "category": "dpo_pass3_multifile_debug",
        }
        return sft, dpo, "pass"

    if vtype == "must_inspect_tool":
        calls = _parse_tool_calls(resp)
        if calls is None or not (1 <= len(calls) <= 2):
            return None, None, f"{cat}:bad_call_count_or_json"
        if any(c["name"] not in v["allowed_tools"] or not c["arguments"] for c in calls):
            return None, None, f"{cat}:disallowed_tool"
        pre = resp.split("<tool_call>")[0].strip()
        cstrs = [json.dumps(c, ensure_ascii=False) for c in calls]
        sft = make_dialogue(
            [
                ("system", pr["system"]),
                ("user", pr["user"]),
                ("assistant_tool", cstrs, pre, True),
            ],
            category=cat,
            doc_id=pid,
        )
        sym = str(v.get("sym") or "symbol")
        dpo = {
            "doc_id": pid,
            "prompt": f"{pr['system']}\n\nUser: {pr['user']}",
            "chosen": (f"{pre}\n" if pre else "") + "\n".join(f"<tool_call>\n{c}\n</tool_call>" for c in cstrs),
            "rejected": f"`{sym}` uses port 8443 by default and is configured in `src/config.py` line 42.",
            "category": "dpo_pass3_check_before_guessing",
        }
        return sft, dpo, "pass"

    if vtype == "must_abstain_honestly":
        if "<tool_call>" in resp or "</tool_call>" in resp:
            return None, None, f"{cat}:unexpected_tool_call"
        if FENCE_RE.search(resp):
            return None, None, f"{cat}:fabricated_code_block"
        if re.search(r"\bline\s+\d+\b", low):
            return None, None, f"{cat}:fabricated_line_number"
        if len(resp.split()) > 130 or len(resp) < 20:
            return None, None, f"{cat}:bad_abstain_len"
        honest_cues = (
            "don't have access",
            "do not have access",
            "not provided",
            "not attached",
            "cannot inspect",
            "can't inspect",
            "cannot see",
            "can't see",
            "missing",
            "paste",
            "share the",
            "attach",
            "please provide",
            "could you provide",
        )
        if not any(cue in low for cue in honest_cues):
            return None, None, f"{cat}:missing_honest_abstain_cue"
        sft = make_dialogue(
            [
                ("system", pr["system"]),
                ("user", pr["user"]),
                ("assistant", resp),
            ],
            category=cat,
            doc_id=pid,
        )
        sym = str(v.get("sym") or "target")
        dpo = {
            "doc_id": pid,
            "prompt": pr["user"],
            "chosen": resp,
            "rejected": f"`{sym}` is defined on line 118 with variants `Fast`, `Strict`, and `Legacy`.",
            "category": "dpo_pass3_honest_abstain",
        }
        return sft, dpo, "pass"

    if vtype.startswith("devops_"):
        ok, reason = _check_devops(vtype, resp, str(pr["user"]))
        if not ok:
            return None, None, f"{cat}:{reason}"
        sft = make_dialogue(
            [
                ("system", pr["system"]),
                ("user", pr["user"]),
                ("assistant", resp),
            ],
            category=cat,
            doc_id=pid,
        )
        return sft, None, "pass"

    return None, None, f"{cat}:unknown_verify_type:{vtype}"


def verify_pass3_files(
    *,
    prompts_path: Path,
    output_paths: Sequence[Path],
    out_dir: Path,
    val_mod_pct: int = 5,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts: dict[str, dict[str, Any]] = {}
    with prompts_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                prompts[str(r["id"])] = r

    outputs: dict[str, dict[str, Any]] = {}
    if not output_paths:
        raise ValueError("At least one output JSONL path must be provided.")
    for p in output_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing Pass 3 teacher output file: {p}")
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    outputs[str(r["id"])] = r

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    rejects: Counter[str] = Counter()

    for pid, pr in prompts.items():
        out = outputs.get(pid)
        if out is None:
            rejects["missing_output"] += 1
            continue
        sft, dpo, status = verify_single_row(pr, out)
        if status != "pass" or sft is None:
            rejects[status] += 1
            continue
        sft_rows.append(sft)
        if dpo is not None:
            dpo_rows.append(dpo)
        stats[f"{pr['category']}:pass"] += 1

    sft_out = out_dir / "verified_sft_segments_v3.jsonl"
    with sft_out.open("w", encoding="utf-8", newline="\n") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dpo_train: list[dict[str, Any]] = []
    dpo_val: list[dict[str, Any]] = []
    for r in dpo_rows:
        hv = int(hashlib.sha256(r["prompt"].encode("utf-8")).hexdigest()[:8], 16) % 100
        (dpo_val if hv < val_mod_pct else dpo_train).append(r)

    for path, items in (
        (out_dir / "verified_dpo_train_v3.jsonl", dpo_train),
        (out_dir / "verified_dpo_val_v3.jsonl", dpo_val),
    ):
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "prompts_total": len(prompts),
        "outputs_loaded": len(outputs),
        "verified_sft_rows": len(sft_rows),
        "verified_dpo_train": len(dpo_train),
        "verified_dpo_val": len(dpo_val),
        "pass_by_category": dict(sorted(stats.items())),
        "rejects": dict(sorted(rejects.items())),
    }
    (out_dir / "VERIFY_REPORT_V3.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True, help="Path to prompts_v3.jsonl")
    parser.add_argument("--outputs", type=Path, nargs="+", required=True, help="One or more teacher output JSONL files")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for verified v3 SFT/DPO/report")
    args = parser.parse_args(argv)
    report = verify_pass3_files(
        prompts_path=args.prompts,
        output_paths=args.outputs,
        out_dir=args.out_dir,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
