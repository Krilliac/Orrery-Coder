"""Unit tests for Stage 3 teacher merge/sanitize/decon and NariQ-aware imatrix v2 builders."""
from __future__ import annotations

import json
import sys
from pathlib import Path

FACTORY_DIR = Path(__file__).resolve().parent
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

from build_imatrix_calib_v2 import build_imatrix_calib_v2
from stage3_teacher_merge_and_decon import merge_and_clean


def _seg_row(doc_id: str, cat: str, user_txt: str, asst_txt: str) -> dict:
    return {
        "segments": [
            {"text": "", "supervised": False, "special_id": 4},
            {"text": "system\nYou are Orrery.", "supervised": False},
            {"text": "", "supervised": False, "special_id": 5},
            {"text": "\n", "supervised": False},
            {"text": "", "supervised": False, "special_id": 4},
            {"text": "user\n", "supervised": False},
            {"text": user_txt, "supervised": False},
            {"text": "", "supervised": False, "special_id": 5},
            {"text": "\n", "supervised": False},
            {"text": "", "supervised": False, "special_id": 4},
            {"text": "assistant\n", "supervised": False},
            {"text": asst_txt, "supervised": True},
            {"text": "", "supervised": True, "special_id": 5},
        ],
        "meta": {"doc_id": doc_id, "category": cat},
    }


def test_merge_and_clean_prunes_judge_fails_meta_leaks_and_bug_hints(tmp_path: Path) -> None:
    sft_in = tmp_path / "sft.jsonl"
    rows = [
        _seg_row("ok_rev", "advanced_code_review_pairs", "def f(x):\n    return x + 1  # BUG: off by one\n", "Fix: return x."),
        _seg_row("ok_rev_dup", "advanced_code_review_pairs", "def f(x):\n    return x + 1  # BUG: off by one\n", "Fix: return x."),
        _seg_row("fail_rev", "advanced_code_review_pairs", "bad review prompt", "bad review answer"),
        _seg_row("meta_leak", "advanced_code_review_pairs", "Generate ONE self-contained example variant #001", "answer"),
        _seg_row("tool_ok", "agent_multiturn_subagent_hermes", "Read foo.py", '<tool_call>\n{"name":"read_file"}\n</tool_call>'),
    ]
    sft_in.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    judge = tmp_path / "judge.jsonl"
    judge.write_text(json.dumps({"id": "fail_rev", "category": "advanced_code_review_pairs", "score": 2, "verdict": "FAIL"}) + "\n", encoding="utf-8")

    static_val = tmp_path / "static_val.jsonl"
    static_val.write_text(json.dumps({"prompt": "locked val prompt", "chosen": "good", "rejected": "bad", "category": "static"}) + "\n", encoding="utf-8")

    static_train = tmp_path / "static_train.jsonl"
    static_train.write_text(
        "\n".join([
            json.dumps({"prompt": "locked val prompt", "chosen": "alt good", "rejected": "bad", "category": "static"}),
            json.dumps({"prompt": "LOCKED   VAL\nPROMPT", "chosen": "case-only dup", "rejected": "bad", "category": "static"}),
            json.dumps({"prompt": "clean train prompt", "chosen": "good", "rejected": "bad", "category": "static"}),
        ]) + "\n",
        encoding="utf-8",
    )

    teacher_dpo = tmp_path / "teacher_dpo.jsonl"
    teacher_dpo.write_text(
        "\n".join([
            json.dumps({"prompt": "bad review prompt", "chosen": "a", "rejected": "b", "category": "dpo_adv_review_python"}),
            json.dumps({"prompt": "def g(x):\n    return x  // BUG: leak", "chosen": "fix", "rejected": "wrong", "category": "dpo_adv_review_cpp"}),
        ]) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    report = merge_and_clean(
        sft_inputs=[sft_in],
        judge_files=[judge],
        static_dpo_train=static_train,
        static_dpo_val=static_val,
        teacher_dpo_files=[teacher_dpo],
        out_dir=out_dir,
    )

    assert report["sft_merged_rows"] == 2  # ok_rev + tool_ok (dup, judge fail, meta leak dropped)
    merged_sft = [json.loads(ln) for ln in (out_dir / "merged_clean_sft_segments.jsonl").read_text(encoding="utf-8").splitlines()]
    rev_text = "".join(s.get("text", "") for s in merged_sft[0]["segments"])
    assert "# BUG:" not in rev_text

    # Verify strict prompt-level disjointness and judge-fail removal in DPO
    dpo_tr = [json.loads(ln) for ln in (out_dir / "stage3b_dpo_merged_train.jsonl").read_text(encoding="utf-8").splitlines()]
    dpo_va = [json.loads(ln) for ln in (out_dir / "stage3b_dpo_merged_val.jsonl").read_text(encoding="utf-8").splitlines()]
    tr_prompts = {" ".join(r["prompt"].lower().split()) for r in dpo_tr}
    va_prompts = {" ".join(r["prompt"].lower().split()) for r in dpo_va}
    assert tr_prompts.isdisjoint(va_prompts)
    assert "bad review prompt" not in tr_prompts and "bad review prompt" not in va_prompts
    assert all("// BUG:" not in r["prompt"] for r in dpo_tr + dpo_va)


def test_build_imatrix_calib_v2_renders_special_tokens_and_fim(tmp_path: Path) -> None:
    base = tmp_path / "base.txt"
    base.write_text("Base calibration text.\n", encoding="utf-8")

    sft = tmp_path / "sft.jsonl"
    sft.write_text(
        json.dumps(_seg_row("t1", "agent_multiturn_subagent_hermes", "Inspect", "<tool_call>{}</tool_call>")) + "\n",
        encoding="utf-8",
    )

    fim = tmp_path / "fim.jsonl"
    fim.write_text(json.dumps({"filename": "app.py", "prefix": "def f():\n    ", "suffix": "\n", "middle": "return 1"}) + "\n", encoding="utf-8")

    out = tmp_path / "calib_v2.txt"
    summary = build_imatrix_calib_v2(base_calib=base, out_calib=out, sft_files=[sft], fim_file=fim)
    txt = out.read_text(encoding="utf-8")
    assert "Base calibration text." in txt
    assert "<|im_start|>" in txt
    assert "<tool_call>" in txt
    assert "<|file_sep|>app.py" in txt
    assert "<|fim_prefix|>" in txt
    assert summary["special_counts"]["<|file_sep|>"] == 1
    assert summary["special_counts"]["<tool_call>"] == 1
