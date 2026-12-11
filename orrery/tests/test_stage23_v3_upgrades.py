"""Comprehensive CPU-only tests for Orrery Stage 2 v3 & Stage 3 v2/3B/3C/3E upgrades.

Verifies:
  1. ChatML v1 alignment (`orrery/formats.py` parity): zero legacy IDs 6..9, stray ID 9 refused,
     `assistant\\n` strictly unsupervised, consecutive tool turns merged into one `user` turn,
     and real `<think>` (20) / `</think>` (21) balanced & supervised.
  2. `train_lm --reinit-control-rows` mean-initializes untrained control rows `(4,5,14,16..21)` on fresh
     `--resume` and preserves trained embeddings when `--resume-state` restores a checkpoint.
  3. `orrery_cloud_train` recipes `d1-stage2-4k` (with `--reinit-control-rows`) & `d1-stage2-8k-tail`.
  4. Multi-family `prepare_stage2_bundle(..., extra_families=...)` + SHA-256 decontamination proof binding.
  5. `build_stage2_repo_4k_fim`: `<|repo_name|>` (14) + multi-file 4K FIM without internal `<|file_sep|>` (15).
  6. `fetch_stage2_v3_upgrades._parse_toolace_calls` (single, parallel, spaced-name calls).
  7. `generate_stage2_v3_exec_and_systems` (real execution tracing + parallel MCP tools).
  8. `generate_stage3_polish_sft` (all 7 new Stage 3 v2 categories, real `<think>` 20/21, zero legacy 6..9).
  9. `build_stage3_dpo_pairs` passes `orrery.posttrain_preferences.read_preferences` end-to-end.
 10. `stage3c_rft_consolidate` fail-closed gates + SFT/DPO/ledger outputs.
 11. `build_imatrix_calibration_corpus` domain rendering + decontamination + zero leaks.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
FACTORY_DIR = REPO_ROOT / "orrery-zero" / "factory"
HF_CLOUD_DIR = REPO_ROOT / "orrery-zero" / "hf_cloud"
for _p in (str(REPO_ROOT), str(FACTORY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orrery import formats, posttrain_preferences, train_lm  # noqa: E402
from orrery.tests.test_stage2_prep_seams import _make_bytelevel_tok, _make_pretrain_py_shards, _make_tiny_stage1_hf_ckpt  # noqa: E402


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_chatml_v1_normalization_and_legacy_rejection() -> None:
    prep = _load("prep_v3_t", FACTORY_DIR / "prepare_stage2_annealing.py")

    # 1. Legacy segments (6/7/8/9) cleanly upgrade to text-role ChatML v1 with `assistant\n` unsupervised.
    legacy = {
        "segments": [
            {"text": "", "special_id": 4, "supervised": False},
            {"text": "", "special_id": 6, "supervised": False},
            {"text": "\nYou are helpful.", "special_id": None, "supervised": False},
            {"text": "", "special_id": 5, "supervised": False},
            {"text": "\n", "special_id": None, "supervised": False},
            {"text": "", "special_id": 4, "supervised": False},
            {"text": "", "special_id": 8, "supervised": False},
            {"text": "\nHello!", "special_id": None, "supervised": True},
            {"text": "", "special_id": 5, "supervised": True},
            {"text": "\n", "special_id": None, "supervised": False},
            {"text": "", "special_id": 4, "supervised": False},
            {"text": "", "special_id": 9, "supervised": False},
            {"text": "\n", "special_id": None, "supervised": False},
            {"text": "", "special_id": 18, "supervised": False},
            {"text": "\n{\"ok\":true}\n", "special_id": None, "supervised": False},
            {"text": "", "special_id": 19, "supervised": False},
            {"text": "", "special_id": 5, "supervised": False},
            {"text": "\n", "special_id": None, "supervised": False},
        ]
    }
    segs = prep.row_to_segments(legacy)
    sids = {s.special_id for s in segs if s.special_id is not None}
    assert not (sids & {6, 7, 8, 9}), f"Legacy role IDs leaked: {sids}"
    # Check assistant\n is strictly unsupervised and Hello! is supervised
    asst_headers = [s for s in segs if s.text == "assistant\n"]
    assert len(asst_headers) == 1 and asst_headers[0].supervised is False
    assert any(s.text == "Hello!" and s.supervised is True for s in segs)
    assert any(s.text == "user\n" and s.supervised is False for s in segs)

    # 2. Stray ID 9 inside an assistant turn (old THOUGHT_ID=9 bug) MUST fail closed!
    bad_stray9 = {
        "segments": [
            {"text": "", "special_id": 4, "supervised": False},
            {"text": "assistant\n", "special_id": None, "supervised": False},
            {"text": "", "special_id": 9, "supervised": True},
            {"text": "oops", "special_id": None, "supervised": True},
            {"text": "", "special_id": 5, "supervised": True},
        ]
    }
    with pytest.raises(ValueError, match="Stray legacy role token"):
        prep.row_to_segments(bad_stray9)

    # 3. Messages with <think>, <tool_call>, and consecutive tool responses match formats.py!
    msg_row = {
        "messages": [
            {"role": "user", "content": "Check a and b."},
            {"role": "assistant", "content": "<think>\nNeed both.\n</think>\n<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a\"}}\n</tool_call>"},
            {"role": "tool", "content": "{\"a\":1}"},
            {"role": "tool", "content": "{\"b\":2}"},
            {"role": "assistant", "content": "Done."},
        ]
    }
    msegs = prep.row_to_segments(msg_row)
    msids = [s.special_id for s in msegs if s.special_id is not None]
    assert not (set(msids) & {6, 7, 8, 9})
    assert msids.count(20) == 1 and msids.count(21) == 1
    assert msids.count(16) == 1 and msids.count(17) == 1
    assert msids.count(18) == 2 and msids.count(19) == 2
    # Two consecutive tool messages merge into ONE <|im_start|>user turn -> 4 total <|im_start|> turns, not 5!
    assert msids.count(4) == 4 and msids.count(5) == 4

    # 4. Literal code mentioning <think> / unbalanced <tool_call> MUST stay literal text (no bogus special IDs)!
    code_row = {
        "prompt": "Write a regex parser.",
        "response": 'import re\nPAT = re.compile(r"<think>.*?</think>")\n# note: unclosed <tool_call> marker in comment\n',
    }
    csegs = prep.row_to_segments(code_row)
    csids = [s.special_id for s in csegs if s.special_id is not None]
    assert set(csids) == {4, 5}, f"Literal code tags must NOT become special IDs: {csids}"

    # 5. Legacy role immediately followed by special_id still gets newline header, and supervised assistant\n is demoted.
    edge_legacy = {
        "segments": [
            {"text": "", "special_id": 4, "supervised": False},
            {"text": "", "special_id": 9, "supervised": False},
            {"text": "", "special_id": 18, "supervised": False},
            {"text": "ok", "special_id": None, "supervised": False},
            {"text": "", "special_id": 19, "supervised": False},
            {"text": "", "special_id": 5, "supervised": False},
            {"text": "", "special_id": 4, "supervised": False},
            {"text": "assistant\n", "special_id": None, "supervised": True},
            {"text": "done", "special_id": None, "supervised": True},
            {"text": "", "special_id": 5, "supervised": True},
        ]
    }
    esegs = prep.row_to_segments(edge_legacy)
    assert any(s.text == "user\n" and not s.supervised for s in esegs)
    assert any(s.text == "assistant\n" and not s.supervised for s in esegs)


def test_reinit_control_rows_and_cloud_recipes(tmp_path: Path) -> None:
    ct = _load("ct_v3_t", HF_CLOUD_DIR / "orrery_cloud_train.py")
    assert "--reinit-control-rows" in ct.TRAIN_FLAG_ALLOWLIST
    assert "--reinit-control-rows" in ct.TRAIN_RECIPES["d1-stage2-4k"]["flags"]
    assert "d1-stage2-8k-tail" in ct.TRAIN_RECIPES
    assert ct.TRAIN_RECIPES["d1-stage2-8k-tail"]["seq_len"] == 8192
    assert "--rope-theta=150000" in ct.TRAIN_RECIPES["d1-stage2-8k-tail"]["flags"]

    tok_dir = tmp_path / "tok"
    tok, tok_sha = _make_bytelevel_tok(tok_dir)
    pre_dir = tmp_path / "pre"
    _make_pretrain_py_shards(pre_dir, tok, tok_sha)
    ckpt = _make_tiny_stage1_hf_ckpt(tmp_path / "stage1_hf", tok)

    # Set control rows to extreme sentinel (-99.0) in the Stage 1 checkpoint so we can prove reinit works.
    from orrery.modeling_orrery import OrreryForCausalLM
    m = OrreryForCausalLM.from_pretrained(ckpt)
    with torch.no_grad():
        m.get_input_embeddings().weight[4].fill_(-99.0)
        m.get_input_embeddings().weight[20].fill_(-99.0)
    m.save_pretrained(ckpt, safe_serialization=True)

    # --reinit-control-rows without --resume must fail closed!
    with pytest.raises(ValueError, match="--reinit-control-rows requires --resume"):
        train_lm.main([
            "--preset", "tiny",
            "--reinit-control-rows",
            "--data-dir", str(pre_dir),
            "--tokenizer-dir", str(tok_dir),
            "--seq-len", "32",
            "--batch-size", "1",
            "--grad-accum", "1",
            "--steps", "2",
            "--device", "cpu",
            "--out", str(tmp_path / "run_bad_reinit"),
        ])

    out_run = tmp_path / "run_reinit"
    ret = train_lm.main([
        "--resume", str(ckpt),
        "--reinit-control-rows",
        "--rope-theta", "50000",
        "--data-dir", str(pre_dir),
        "--tokenizer-dir", str(tok_dir),
        "--seq-len", "32",
        "--batch-size", "1",
        "--grad-accum", "1",
        "--steps", "2",
        "--save-state-every", "1",
        "--keep-last", "2",
        "--warmup", "1",
        "--eval-every", "0",
        "--skip-init-eval",
        "--skip-samples",
        "--device", "cpu",
        "--out", str(out_run),
    ])
    state_pts = sorted((out_run / "runs").rglob("state.step*.pt"))
    assert len(state_pts) >= 2
    step1_pt = state_pts[0]
    st = torch.load(step1_pt, map_location="cpu", weights_only=True)
    # Row 4 and 20 must no longer sit at -99.0 after mean-reinit!
    emb_key = next(k for k in st["model_state_dict"] if k.endswith("embed_tokens.weight"))
    assert float(st["model_state_dict"][emb_key][4].abs().mean()) < 5.0
    assert float(st["model_state_dict"][emb_key][20].abs().mean()) < 5.0

    # Burst-2 `--resume-state` from step 1 -> step 2 WITHOUT --allow-resume-mismatch
    # must pass validate_resume_config AND preserve trained rows (must NOT re-reinit)!
    for k in list(st["model_state_dict"].keys()):
        if k.endswith("embed_tokens.weight") or k.endswith("lm_head.weight"):
            st["model_state_dict"][k][20].fill_(7.5)
    torch.save(st, step1_pt)
    ret2 = train_lm.main([
        "--resume", str(ckpt),
        "--resume-state", str(step1_pt),
        "--reinit-control-rows",
        "--rope-theta", "50000",
        "--data-dir", str(pre_dir),
        "--tokenizer-dir", str(tok_dir),
        "--seq-len", "32",
        "--batch-size", "1",
        "--grad-accum", "1",
        "--steps", "2",
        "--save-state-every", "1",
        "--warmup", "1",
        "--eval-every", "0",
        "--skip-init-eval",
        "--skip-samples",
        "--device", "cpu",
        "--out", str(out_run),
    ])
    hf_dir2 = Path(ret2["release_dir"]) if isinstance(ret2, dict) and ret2.get("release_dir") else sorted(out_run.glob("orrery-*"))[-1]
    m_after2 = OrreryForCausalLM.from_pretrained(hf_dir2)
    assert float(m_after2.get_input_embeddings().weight.detach()[20].mean()) > 5.0


def test_extra_families_repo4k_toolace_exec_stage3_dpo_rft_imatrix(tmp_path: Path) -> None:
    prep = _load("prep_v3_extra", FACTORY_DIR / "prepare_stage2_annealing.py")
    repo_mod = _load("repo4k_t", FACTORY_DIR / "build_stage2_repo_4k_fim.py")
    fetch_v3 = _load("fetch_v3_t", FACTORY_DIR / "fetch_stage2_v3_upgrades.py")
    gen_v3 = _load("gen_v3_t", FACTORY_DIR / "generate_stage2_v3_exec_and_systems.py")
    gen_s3 = _load("gen_s3_v2_t", FACTORY_DIR / "generate_stage3_polish_sft.py")
    dpo_mod = _load("dpo_t", FACTORY_DIR / "build_stage3_dpo_pairs.py")
    rft_mod = _load("rft_t", FACTORY_DIR / "stage3c_rft_consolidate.py")
    imatrix_mod = _load("imatrix_t", FACTORY_DIR / "build_imatrix_calibration_corpus.py")

    # 1. ToolACE parser handles parallel spaced, hyphenated, dotted names in ANY position + JSON literals
    parsed = fetch_v3._parse_toolace_calls('[GetQuote(symbol="NVDA"), Market Trends API(country="us", limit=3, live=true), api.v1.get-user(id=null)]')
    assert parsed == [
        {"name": "GetQuote", "arguments": {"symbol": "NVDA"}},
        {"name": "Market Trends API", "arguments": {"country": "us", "limit": 3, "live": True}},
        {"name": "api.v1.get-user", "arguments": {"id": None}},
    ]

    # 1b. _unified_diff produces exact single-hunk 1-/1+ diff even when clean lacks trailing newline
    ud = gen_v3._unified_diff("def f(x):\n    return x + 1\n", "def f(x):\n    return x + 2", "f.py")
    minus_lines = [l for l in ud.splitlines() if l.startswith("-") and not l.startswith("---")]
    plus_lines = [l for l in ud.splitlines() if l.startswith("+") and not l.startswith("+++")]
    assert minus_lines == ["-    return x + 1"] and plus_lines == ["+    return x + 2"]

    # 2. Repo 4K FIM emits <|repo_name|> (14) and zero internal <|file_sep|> (15)
    split_dir = tmp_path / "split_train"
    split_dir.mkdir()
    big_body = "\n".join(f"def helper_{i}(x): return x + {i}  # padding line for 4k pack" for i in range(60))
    (split_dir / "python.jsonl").write_text(
        "\n".join(
            json.dumps({"repo": f"org/repo_{r}", "path": f"pkg/mod_{f}.py", "text": big_body + f"\n# file {r}_{f}\n"})
            for r in range(4)
            for f in range(4)
        ) + "\n",
        encoding="utf-8",
    )
    repo_out = tmp_path / "repo_4k.jsonl"
    r_sum = repo_mod.build_repo_4k_fim(split_dir, repo_out, scale=0.001, fim_prob=0.5, seed=42)
    assert r_sum["total_docs"] >= 2
    for line in repo_out.read_text(encoding="utf-8").splitlines():
        segs = prep.row_to_segments(json.loads(line))
        sids = [s.special_id for s in segs if s.special_id is not None]
        assert 14 in sids and 15 not in sids, f"Repo 4K must use 14 and NEVER internal 15: {sids}"

    # 3. Exec tracing + MCP parallel tools emit balanced <think> (20/21) & parallel <tool_call> (16/17)
    tr_out = tmp_path / "trace.jsonl"
    gen_v3.generate_exec_tracing(tr_out, count=20, seed=7)
    mcp_out = tmp_path / "mcp.jsonl"
    gen_v3.generate_mcp_parallel_systems(mcp_out, count=20, seed=8)
    saw_parallel = False
    for line in mcp_out.read_text(encoding="utf-8").splitlines():
        segs = prep.row_to_segments(json.loads(line))
        sids = [s.special_id for s in segs if s.special_id is not None]
        assert not (set(sids) & {6, 7, 8, 9})
        assert sids.count(16) == sids.count(17) and sids.count(20) == sids.count(21)
        if sids.count(16) >= 2:
            saw_parallel = True
    assert saw_parallel

    # 4. Stage 3 v2 generator emits all 7 new categories, real <think> 20/21, zero legacy 6..9
    s3_out = tmp_path / "s3_v2.jsonl"
    s3_sum = gen_s3.generate_dataset(s3_out, scale=0.1, seed=99)
    for cat in ("code_review_bug_find", "code_review_clean_neg", "terse_multiturn_coref", "negative_constraints", "multifile_refactor", "data_regex_shell_sql", "honest_abstention", "parallel_chained_tools"):
        assert s3_sum["category_counts"].get(cat, 0) >= 1, f"Missing new Stage 3 v2 category {cat}"
    saw_think = False
    for line in s3_out.read_text(encoding="utf-8").splitlines():
        segs = prep.row_to_segments(json.loads(line))
        sids = [s.special_id for s in segs if s.special_id is not None]
        assert not (set(sids) & {6, 7, 8, 9})
        assert sids.count(20) == sids.count(21)
        if 20 in sids:
            saw_think = True
    assert saw_think

    # 5. Stage 3B DPO builder passes real posttrain_preferences.read_preferences
    tok_dir = tmp_path / "tok"
    tok, tok_sha = _make_bytelevel_tok(tok_dir)
    eval_file = tmp_path / "eval.jsonl"
    eval_file.write_text(json.dumps({"prompt": "unique_eval_sentinel_marker_xyz_987654321"}) + "\n", encoding="utf-8")
    dpo_train = tmp_path / "dpo_train.jsonl"
    dpo_val = tmp_path / "dpo_val.jsonl"
    dpo_res = dpo_mod.build_dpo_dataset(dpo_train, split_train_dir=split_dir, val_out_path=dpo_val, eval_paths=[eval_file], scale=0.05, seed=11)
    assert dpo_res["rows_written"] >= 10 and dpo_res["val_rows_written"] >= 1
    posttrain_preferences.configure_chat_tokenizer(tok, False)
    parsed_dpo, _, _, counts = posttrain_preferences.read_preferences(dpo_train, tok, max_length=2048, limit=200)
    assert len(parsed_dpo) >= 10 and counts["used"] >= 10

    # 5b. DPO builder filters ALL 86 reserved markers (including <pad>, <think>, <|file_sep|>)
    assert not dpo_mod._clean_ok("Fix <pad> handling", "good", "bad")
    assert not dpo_mod._clean_ok("Fix x", "<think>hi</think>", "bad")
    assert not dpo_mod._clean_ok("Fix x", "good", "has <|file_sep|> token")

    # 6. Stage 3C RFT consolidation gates bad episodes, resists colliding episode_id across runs, and filters all 86 markers
    ep_in = tmp_path / "episodes.jsonl"
    rft_dir = tmp_path / "rft_out"
    ep_in.write_text(
        "\n".join([
            json.dumps({
                "episode_id": "ep_00001", "failure_class": "test_failure",
                "prompt": "Fix off by one in sum_range.", "failed_attempt": "return sum(range(n))",
                "error_signal": "AssertionError: expected 15 got 10", "delta_diagnosis": "Use range(n + 1).",
                "repaired_attempt": "return sum(range(n + 1))",
                "task_test_command": "pytest -q", "task_test_files": {"tests/test_r.py": "ab" * 32}, "task_editable_paths": ["src/r.py"], "repaired_files_after": {"src/r.py": "x = 1\n"},
                "verification": {"command": "pytest -q", "exit_code": 0, "tests_executed": 3, "tests_failed": 0, "stdout_summary": "3 passed",
                                 "test_files_after": {"tests/test_r.py": "ab" * 32}},
            }),
            # Old-format episode (no task test spec, otherwise "perfect") must be rejected, not accepted.
            json.dumps({
                "episode_id": "old_format", "failure_class": "test_failure",
                "prompt": "Fix y.", "failed_attempt": "return 1", "error_signal": "err",
                "delta_diagnosis": "fix", "repaired_attempt": "return 2",
                "verification": {"command": "pytest -q", "exit_code": 0, "tests_executed": 3, "tests_failed": 0, "stdout_summary": "3 passed"},
            }),
            json.dumps({
                "episode_id": "bad_zero_tests", "failure_class": "test_failure",
                "prompt": "Fix x.", "failed_attempt": "return 1", "error_signal": "err",
                "delta_diagnosis": "fix", "repaired_attempt": "return 2",
                "verification": {"command": "pytest -q", "exit_code": 0, "tests_executed": 0, "tests_failed": 0, "stdout_summary": "0 passed"},
            }),
        ]) + "\n",
        encoding="utf-8",
    )
    rft_res = rft_mod.run_stage3c_consolidation(ep_in, rft_dir, [eval_file], dry_run=False)
    assert rft_res["accepted"] == 1 and rft_res["rejected"] == 2 and rft_res["dpo_pairs_written"] == 1
    assert rft_res["rejection_reasons"].get("missing_task_test_spec") == 1
    assert "ab" * 32 not in (rft_dir / "consolidated_sft_v1.jsonl").read_text(encoding="utf-8")
    assert "ab" * 32 not in (rft_dir / "consolidated_dpo_pairs.jsonl").read_text(encoding="utf-8")

    # Run 2 with colliding episode_id="ep_00001" that is rejected (contaminated + exit_code=1) MUST NOT leak into DPO or overwrite Run 1!
    ep_in2 = tmp_path / "episodes2.jsonl"
    ep_in2.write_text(
        json.dumps({
            "episode_id": "ep_00001", "failure_class": "test_failure",
            "prompt": "unique_eval_sentinel_marker_xyz_987654321", "failed_attempt": "bad",
            "error_signal": "fail", "delta_diagnosis": "none", "repaired_attempt": "still_bad",
            "verification": {"command": "pytest -q", "exit_code": 1, "tests_executed": 1, "tests_failed": 1, "stdout_summary": "1 failed"},
        }) + "\n",
        encoding="utf-8",
    )
    rft_res2 = rft_mod.run_stage3c_consolidation(ep_in2, rft_dir, [eval_file], dry_run=False)
    assert rft_res2["accepted"] == 0 and rft_res2["rejected"] == 1 and rft_res2["dpo_pairs_written"] == 0
    dpo_lines = (rft_dir / "consolidated_dpo_pairs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(dpo_lines) == 1 and "sum_range" in dpo_lines[0]

    # 7. Stage 3E imatrix builder uses no <|endoftext|>, fails closed on missing source, filters Unix home leaks
    im_out = tmp_path / "imatrix.txt"
    im_res = imatrix_mod.build_imatrix_corpus([("s3", s3_out, 15), ("repo", repo_out, 5)], im_out, [eval_file], seed=5)
    assert im_res["chunks_written"] >= 10
    text_im = im_out.read_text(encoding="utf-8")
    assert "<|im_start|>assistant\n" in text_im and "<|repo_name|>" in text_im and "<|endoftext|>" not in text_im
    assert imatrix_mod.LEAK_RE.search("/ho" + "me/alice/secret.py") is not None
    with pytest.raises(FileNotFoundError):
        imatrix_mod.build_imatrix_corpus([("missing", tmp_path / "nope.jsonl", 5)], tmp_path / "im2.txt", [eval_file])

    # 8. Multi-family prepare_stage2_bundle rejects "." / bad names / NaN weights, binds all manifests cleanly
    pre_dir = tmp_path / "pre_v4"
    _, base_proof = _make_pretrain_py_shards(pre_dir, tok, tok_sha)
    s2_out = tmp_path / "s2_v3_bundle"
    with pytest.raises(ValueError, match="Invalid extra family name"):
        prep.prepare_stage2_bundle(
            out_dir=tmp_path / "bad_dot", tokenizer_dir=tok_dir, pretrain_shard_dir=pre_dir,
            instruct_jsonls=[tr_out], tool_jsonls=[mcp_out], base_proof_path=base_proof, eval_paths=[eval_file],
            extra_families={".": ([repo_out], 0.2)}, dry_run=True,
        )
    with pytest.raises(ValueError, match="finite value > 0"):
        prep.prepare_stage2_bundle(
            out_dir=tmp_path / "bad_nan", tokenizer_dir=tok_dir, pretrain_shard_dir=pre_dir,
            instruct_jsonls=[tr_out], tool_jsonls=[mcp_out], base_proof_path=base_proof, eval_paths=[eval_file],
            weights={"pretrain_v4_fim": float("nan")}, dry_run=True,
        )
    s2_res = prep.prepare_stage2_bundle(
        out_dir=s2_out,
        tokenizer_dir=tok_dir,
        pretrain_shard_dir=pre_dir,
        instruct_jsonls=[tr_out],
        tool_jsonls=[mcp_out],
        base_proof_path=base_proof,
        eval_paths=[eval_file],
        weights={"pretrain_v4_fim": 0.40, "opencode_instruct": 0.25, "tool_chat_test": 0.15},
        extra_families={"repo_4k_fim": ([repo_out], 0.20)},
        dry_run=False,
    )
    assert s2_res["executed"] is True and s2_res["blocked_hits"] == 0
    proof_doc = json.loads((s2_out / "DECONTAMINATION-PROOF-STAGE2.json").read_text(encoding="utf-8"))
    assert set(proof_doc["family_manifest_sha256"].keys()) == {"pretrain_v4_fim", "opencode_instruct", "tool_chat_test", "repo_4k_fim"}
    # Zero legacy role IDs (6..9) in any ChatML family manifest!
    for fam in ("opencode_instruct", "tool_chat_test", "repo_4k_fim"):
        fm = json.loads((s2_out / fam / "manifest.json").read_text(encoding="utf-8"))
        assert not (set(fm["allowed_special_ids"]) & {6, 7, 8, 9}), f"Legacy IDs in {fam}: {fm['allowed_special_ids']}"


def test_stage3c_loader_bad_types_and_batch_survives_pathological_episode(tmp_path: Path) -> None:
    rft_mod = _load("rft_t2", FACTORY_DIR / "stage3c_rft_consolidate.py")
    eval_file = tmp_path / "eval.jsonl"
    eval_file.write_text(json.dumps({"prompt": "unique_eval_sentinel_marker_xyz_987654321"}) + "\n", encoding="utf-8")
    h = "cd" * 32

    def row(eid: str, prompt: str, repaired: str, *, test_hash=h, after_hash=h) -> str:  # type: ignore[no-untyped-def]
        return json.dumps({
            "episode_id": eid, "failure_class": "test_failure", "prompt": prompt, "failed_attempt": "a = 1",
            "error_signal": "err", "delta_diagnosis": "fix", "repaired_attempt": repaired,
            "task_test_command": "pytest -q", "task_test_files": {"tests/test_r.py": test_hash},
            "task_editable_paths": ["src/r.py"], "repaired_files_after": {"src/r.py": "x = 1\n"}, "metadata": {"language": "python"},
            "verification": {"command": "pytest -q", "exit_code": 0, "tests_executed": 2, "tests_failed": 0,
                             "test_files_after": {"tests/test_r.py": after_hash}},
        })

    ep_in = tmp_path / "eps.jsonl"
    ep_in.write_text("\n".join([
        row("good1", "Fix alpha.", "a = 2"),
        row("deep", "Fix beta.", "a = " + "-" * 300000 + "1"),
        row("nullhash", "Fix gamma.", "a = 3", test_hash=None, after_hash=None),
        row("boolhash", "Fix delta.", "a = 4", test_hash=True, after_hash=True),
        row("shorthash", "Fix epsilon.", "a = 5", test_hash="x", after_hash="x"),
        row("good2", "Fix zeta.", "a = 6"),
    ]) + "\n", encoding="utf-8")
    eps = rft_mod._load_episodes(ep_in)
    assert eps[2].task_test_files == {"tests/test_r.py": None}  # no str() coercion in the loader
    out = tmp_path / "out"
    res = rft_mod.run_stage3c_consolidation(ep_in, out, [eval_file], dry_run=False)
    assert res["accepted"] == 2 and res["rejected"] == 4
    assert res["rejection_reasons"]["repaired_attempt_unparseable"] == 1
    assert res["rejection_reasons"]["bad_spec_types"] == 2
    assert res["rejection_reasons"]["bad_hash_format:tests/test_r.py"] == 1
    assert res["dpo_pairs_written"] == 2  # the DPO step ran for the surviving episodes


def test_stage3c_loader_malformed_lines_and_receipt_numbers_do_not_abort_batch(tmp_path: Path) -> None:
    rft_mod = _load("rft_t3", FACTORY_DIR / "stage3c_rft_consolidate.py")
    eval_file = tmp_path / "eval.jsonl"
    eval_file.write_text(json.dumps({"prompt": "unique_eval_sentinel_marker_xyz_987654321"}) + "\n", encoding="utf-8")
    h = "ef" * 32
    base = {
        "episode_id": "g", "failure_class": "test_failure", "prompt": "Fix.", "failed_attempt": "a = 1", "error_signal": "err",
        "delta_diagnosis": "fix", "repaired_attempt": "a = 2", "task_test_command": "pytest -q",
        "task_test_files": {"tests/test_r.py": h}, "task_editable_paths": ["src/r.py"],
        "repaired_files_after": {"src/r.py": "a = 2\n"}, "metadata": {"language": "python"},
        "verification": {"command": "pytest -q", "exit_code": 0, "tests_executed": 1, "tests_failed": 0,
                         "test_files_after": {"tests/test_r.py": h}},
    }

    def with_ver(**kw):  # type: ignore[no-untyped-def]
        o = json.loads(json.dumps(base))
        o["verification"].update(kw)
        o["prompt"] = f"Fix {sorted(kw.items())}."
        return json.dumps(o)

    lines = [
        json.dumps({**base, "prompt": "Fix good one."}),
        "{not json",
        "[1, 2]",
        json.dumps({**base, "prompt": "Fix verif list.", "verification": [1]}),
        json.dumps({**base, "prompt": "Fix meta list.", "metadata": [1]}),
        with_ver(exit_code="abc"),
        with_ver(exit_code="0"),
        with_ver(exit_code=0.9),
        with_ver(tests_failed=0.9),
        with_ver(tests_executed=1.0),
        json.dumps({**base, "prompt": "Fix files list.", "task_test_files": ["x"]}),
        json.dumps({**base, "prompt": "Fix good two."}),
    ]
    ep_in = tmp_path / "eps.jsonl"
    ep_in.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    res = rft_mod.run_stage3c_consolidation(ep_in, out, [eval_file], dry_run=False)
    # the two good lines share content apart from the prompt, so both are accepted independently
    assert res["accepted"] == 2 and res["rejected"] == 10
    r = res["rejection_reasons"]
    assert r["malformed_episode_line:2"] == 1 and r["malformed_episode_line:3"] == 1
    assert r["malformed_episode_line:4"] == 1 and r["malformed_episode_line:5"] == 1
    assert sum(1 for k in r if k.startswith("malformed_episode_line:")) == 4
    assert r["bad_spec_types"] == 6  # abc, "0", 0.9, tests_failed 0.9, tests_executed 1.0, task_test_files list
    ledger = [json.loads(x) for x in (out / "update_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(1 for x in ledger if x["status"] == "rejected") == 10
