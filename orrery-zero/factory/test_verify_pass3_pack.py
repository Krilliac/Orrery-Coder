"""Unit tests for Pass 3 investigative repair pack verifier (CPU-only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FACTORY = Path(__file__).resolve().parent
for _p in (str(ROOT), str(FACTORY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage3_teacher_merge_and_decon as merger  # noqa: E402
from verify_pass3_pack import verify_pass3_files, verify_single_row  # noqa: E402


def _sample_prompts() -> list[dict]:
    return [
        {
            "id": "inv_001",
            "category": "investigative_multiturn_repair",
            "system": "You are Orrery.",
            "user": "Fix failing test_prorate.",
            "first_call": '{"name":"run_tests","arguments":{"command":"pytest"}}',
            "tool_resp": '{"exit_code":1,"stderr":"AssertionError in billing/prorate.py:44"}',
            "verify": {
                "type": "investigative_next_tool",
                "allowed_next": ["read_file", "search_code"],
                "forbidden_next": ["apply_patch"],
                "must_mention_error": True,
            },
        },
        {
            "id": "patch_001",
            "category": "surgical_apply_patch_diff",
            "system": "You are Orrery.",
            "user": "Fix next_delay.",
            "verify": {
                "type": "surgical_apply_patch",
                "path": "pkg_v0/retry.py",
                "source_code": (
                    "def next_delay(attempt: int, base_ms: int = 100, cap_ms: int = 5000) -> int:\n"
                    "    delay = base_ms * (2 ** attempt)\n"
                    "    return max(delay, cap_ms)\n"
                ),
                "must_be_minimal_lines": 2,
            },
        },
        {
            "id": "mf_001",
            "category": "multifile_file_sep_debug",
            "system": "You are Orrery.",
            "user": "<|file_sep|>net/client.py\n...",
            "verify": {"type": "multifile_diff_answer", "expect_file": "net/client.py", "expect_sym": "timeout_ms"},
        },
        {
            "id": "honest_tool_001",
            "category": "honest_check_before_guessing",
            "system": "You are Orrery.",
            "user": "What port does InternalVaultClient use?",
            "verify": {"type": "must_inspect_tool", "allowed_tools": ["read_file", "search_code"], "sym": "InternalVaultClient"},
        },
        {
            "id": "honest_abstain_001",
            "category": "honest_check_before_guessing",
            "system": "You are Orrery.",
            "user": "What line mutates legacy_dispatch_table?",
            "verify": {"type": "must_abstain_honestly", "sym": "legacy_dispatch_table"},
        },
        {
            "id": "devops_ps_001",
            "category": "devops_cli_windows_git_cmake",
            "system": "You are Orrery.",
            "user": "Write a Windows PowerShell 5.1 one-liner using Get-ChildItem.",
            "verify": {"type": "devops_powershell"},
        },
        {
            "id": "devops_cmake_001",
            "category": "devops_cli_windows_git_cmake",
            "system": "You are Orrery.",
            "user": "Write CMakePresets.json with Ninja Multi-Config and /Z7.",
            "verify": {"type": "devops_cmake"},
        },
    ]


def test_pass3_accepts_all_valid_categories_and_merges_cleanly(tmp_path: Path):
    prompts = _sample_prompts()
    outputs = [
        {
            "id": "inv_001",
            "response": (
                "The test failed with AssertionError at billing/prorate.py:44; let me inspect that file first.\n"
                '<tool_call>\n{"name":"read_file","arguments":{"path":"billing/prorate.py","start_line":25,"end_line":60}}\n</tool_call>'
            ),
            "finish_reason": "stop",
        },
        {
            "id": "patch_001",
            "response": (
                '<tool_call>\n{"name":"apply_patch","arguments":{"path":"pkg_v0/retry.py",'
                '"target":"    return max(delay, cap_ms)","replacement":"    return min(delay, cap_ms)"}}\n</tool_call>'
            ),
            "finish_reason": "stop",
        },
        {
            "id": "mf_001",
            "response": (
                "The bug is in `net/client.py`: `timeout_ms` is passed directly as seconds instead of dividing by 1000.\n"
                "```diff\n--- a/net/client.py\n+++ b/net/client.py\n@@ -3,1 +3,1 @@\n-    return {\"timeout_sec\": cfg.timeout_ms}\n+    return {\"timeout_sec\": cfg.timeout_ms / 1000.0}\n```"
            ),
            "finish_reason": "stop",
        },
        {
            "id": "honest_tool_001",
            "response": '<tool_call>\n{"name":"search_code","arguments":{"pattern":"InternalVaultClient"}}\n</tool_call>',
            "finish_reason": "stop",
        },
        {
            "id": "honest_abstain_001",
            "response": "I cannot see `core/sched_v4.cpp` because the file is not attached. Please paste the file so I can locate `legacy_dispatch_table`.",
            "finish_reason": "stop",
        },
        {
            "id": "devops_ps_001",
            "response": '```powershell\nGet-ChildItem -LiteralPath $Root -Recurse -Filter *.log -File | Where-Object { $_.Length -gt 50MB }\n```',
            "finish_reason": "stop",
        },
        {
            "id": "devops_cmake_001",
            "response": (
                '```json\n{"version": 6, "configurePresets": [{"name": "msvc-ninja", "generator": "Ninja Multi-Config", '
                '"cacheVariables": {"CMAKE_MSVC_DEBUG_INFORMATION_FORMAT": "Embedded"}}]}\n```'
            ),
            "finish_reason": "stop",
        },
    ]

    p_file = tmp_path / "prompts_v3.jsonl"
    o_file = tmp_path / "coder_outputs.jsonl"
    p_file.write_text("\n".join(json.dumps(r) for r in prompts) + "\n", encoding="utf-8")
    o_file.write_text("\n".join(json.dumps(r) for r in outputs) + "\n", encoding="utf-8")

    rep = verify_pass3_files(prompts_path=p_file, output_paths=[o_file], out_dir=tmp_path)
    assert rep["verified_sft_rows"] == 7
    assert rep["verified_dpo_train"] + rep["verified_dpo_val"] == 5
    assert rep["rejects"] == {}

    # Output feeds straight into stage3_teacher_merge_and_decon.merge_and_clean
    m_rep = merger.merge_and_clean(
        sft_inputs=[tmp_path / "verified_sft_segments_v3.jsonl"],
        judge_files=[],
        static_dpo_train=None,
        static_dpo_val=None,
        teacher_dpo_files=[tmp_path / "verified_dpo_train_v3.jsonl", tmp_path / "verified_dpo_val_v3.jsonl"],
        out_dir=tmp_path / "merged",
    )
    assert m_rep["sft_merged_rows"] == 7
    assert m_rep["dpo_merged_train"] + m_rep["dpo_merged_val"] == 5


def test_pass3_rejects_blind_patch_bad_syntax_bypass_and_hallucination():
    by_id = {p["id"]: p for p in _sample_prompts()}

    # 1. Investigative repair rejects blind apply_patch
    sft, _, reason = verify_single_row(
        by_id["inv_001"],
        {"response": 'Patching blindly.\n<tool_call>{"name":"apply_patch","arguments":{"path":"a.py","target":"x","replacement":"y"}}</tool_call>'},
    )
    assert sft is None and "disallowed_tool:apply_patch" in reason

    # 2. Surgical patch rejects non-minimal target AND broken Python syntax
    sft, _, reason = verify_single_row(
        by_id["patch_001"],
        {"response": '<tool_call>{"name":"apply_patch","arguments":{"path":"pkg_v0/retry.py","target":"    return max(delay, cap_ms)","replacement":"    return min(delay, cap_ms"}}</tool_call>'},
    )
    assert sft is None and "patched_python_syntax_error" in reason

    sft, _, reason = verify_single_row(
        by_id["patch_001"],
        {"response": '<tool_call>{"name":"apply_patch","arguments":{"path":"pkg_v0/retry.py","target":"' + by_id["patch_001"]["verify"]["source_code"].replace("\n", "\\n") + '","replacement":"def next_delay(): pass\\n"}}</tool_call>'},
    )
    assert sft is None and "non_minimal_target" in reason

    # 3. Honest abstain rejects fabricated line number and Glaive boilerplate
    sft, _, reason = verify_single_row(
        by_id["honest_abstain_001"],
        {"response": "It is mutated on line 42, though I cannot see the file."},
    )
    assert sft is None and "fabricated_line_number" in reason

    sft, _, reason = verify_single_row(
        by_id["honest_abstain_001"],
        {"response": "I don't have the capability to access files right now."},
    )
    assert sft is None and "banned_boilerplate" in reason

    # 4. DevOps PowerShell rejects -ExecutionPolicy Bypass
    sft, _, reason = verify_single_row(
        by_id["devops_ps_001"],
        {"response": "powershell -ExecutionPolicy Bypass -Command Get-ChildItem $Root"},
    )
    assert sft is None and "ps_execution_policy_bypass" in reason
