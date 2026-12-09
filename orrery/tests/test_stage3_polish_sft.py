"""Tests for Orrery Stage 3 general-chat, identity, system-introspection & edge-rounding SFT."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FACTORY_DIR = REPO_ROOT / "orrery-zero" / "factory"
GEN_PATH = FACTORY_DIR / "generate_stage3_polish_sft.py"
FETCH_PATH = FACTORY_DIR / "fetch_stage3_general_chat.py"
PREP_PATH = FACTORY_DIR / "prepare_stage2_annealing.py"


def _load_mod(path: Path, name: str):
    if str(FACTORY_DIR) not in sys.path:
        sys.path.insert(0, str(FACTORY_DIR))
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_stage3_edges_native_tokens_masks_and_row_to_segments(tmp_path: Path) -> None:
    gen = _load_mod(GEN_PATH, "gen_s3_test")
    prep = _load_mod(PREP_PATH, "prep_s2_test")
    out = tmp_path / "edges.jsonl"
    summary = gen.generate_dataset(out, scale=0.1, seed=1234)
    assert summary["rows_written"] >= 700
    assert summary["uniqueness_pct"] >= 85.0

    required_cats = {
        "general_chat",
        "neg_tool_chat",
        "orrery_identity",
        "env_sys_read",
        "env_sys_honest",
        "env_tool_probe",
        "env_abstain",
        "clarify_safety_gate",
        "tool_error_recovery",
        "verification_discipline",
        "structured_json",
        "structured_yaml",
        "structured_diff",
        "structured_concise",
        "long_context_4k_needle",
        "prompt_injection_defense",
        "surgical_edit_verify",
    }
    assert required_cats.issubset(set(summary["category_counts"].keys()))

    leak_re = re.compile(r"(?i)(C:\\\\?Users\\\\?Nathan|\bnatew\b|D:\\\\?Orrery|D:\\\\?sonder|\bhf_[A-Za-z0-9]{20,}|\bsk-[A-Za-z0-9]{20,})")
    tool_call_rows = 0
    neg_tool_rows = 0

    for line in out.read_text(encoding="utf-8").splitlines():
        assert not leak_re.search(line), f"Unexpected personal/secret match in {line[:120]}"
        row = json.loads(line)
        # Exercise the REAL shard-builder conversion contract!
        parsed = prep.row_to_segments(row)
        assert parsed[0].special_id == 4 and not parsed[0].supervised
        assert all(s.special_id not in (2, 15) for s in parsed), "Outer <file_sep>/<eos> belong to shard builder"

        sids = [s.special_id for s in parsed if s.special_id is not None]
        assert sids.count(4) == sids.count(5)
        assert sids.count(16) == sids.count(17)
        assert sids.count(18) == sids.count(19)
        if 16 in sids:
            tool_call_rows += 1
        if row["meta"]["category"] == "neg_tool_chat":
            neg_tool_rows += 1
            assert 16 not in sids, "neg_tool_chat must never emit <tool_call>"

        # Verify assistant-only masking through real parsed Segment objects
        assert any(s.supervised for s in parsed)
        assert any(not s.supervised for s in parsed)
        in_tool_resp = False
        for s in parsed:
            if s.special_id == 18:
                in_tool_resp = True
            if in_tool_resp:
                assert not s.supervised, "tool_response must stay supervised=False"
            if s.special_id == 19:
                in_tool_resp = False

    assert tool_call_rows >= 200
    assert neg_tool_rows >= 20


def test_ultrachat_formatter_filters_identity_boilerplate() -> None:
    fetch = _load_mod(FETCH_PATH, "fetch_s3_test")
    prep = _load_mod(PREP_PATH, "prep_s2_test")
    bad = fetch.format_conversation(
        [
            {"role": "user", "content": "Who made you?"},
            {"role": "assistant", "content": "As an AI language model developed by OpenAI, I am here to help you with any question!"},
        ],
        "bad_1",
    )
    assert bad is None

    good = fetch.format_conversation(
        [
            {"role": "user", "content": "Explain why indexing a frequently queried SQL column speeds up reads."},
            {"role": "assistant", "content": "An index stores sorted key pointers in a B-tree so the database jumps straight to matching rows in O(log N) instead of scanning every page on disk."},
        ],
        "good_1",
    )
    assert good is not None
    parsed = prep.row_to_segments(good)
    assert any(s.supervised and "B-tree" in s.text for s in parsed)
    assert all(not s.supervised for s in parsed if "frequently queried" in s.text)
