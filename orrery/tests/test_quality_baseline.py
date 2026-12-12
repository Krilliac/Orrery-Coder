"""CPU tests for ``orrery.quality_baseline``: tiny random checkpoint, fixture shard set and EvalPlus-format export.

No network and no real data: the tokenizer is trained on a few strings, the model is a 2-layer random Orrery, the
held-out files and the HumanEval+-format suite are written to ``tmp_path``. Controls execute repo-authored Python
natively (trusted input, the executors' own containment); model samples from the random model are never executed here
(``_run_programs`` is stubbed for untrusted input).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import pytest
import torch

from orrery import formats
from orrery import quality_baseline as QB

CORPUS = [
    "def add(a, b):\n    return a + b\n\nclass Box:\n    def __init__(self, v):\n        self.v = v\n",
    "for f in *.sh; do echo \"$f\"; done\nif [ -z \"$x\" ]; then exit 1; fi\n",
    "import os\nimport sys\n\ndef main(argv):\n    print(len(argv))\n    return 0\n",
] * 40


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _no_isolation_config(monkeypatch, tmp_path_factory):
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)
    monkeypatch.setenv("ORRERY_EXEC_CONFIG", str(tmp_path_factory.getbasetemp() / "no-such-exec-isolation.json"))


@pytest.fixture(scope="module")
def tok_dir(tmp_path_factory):
    from orrery import code_tokenizer

    d = tmp_path_factory.mktemp("tok")
    tok = code_tokenizer.train_code_tokenizer(d, CORPUS, vocab_size=600)
    assert tok.get_vocab()[formats.FILE_SEP] == 15 and tok.convert_tokens_to_ids(formats.EOS) == formats.EOS_ID
    return d


def _make_checkpoint(root: Path, tok_dir: Path, seed: int) -> Path:
    from transformers import PreTrainedTokenizerFast

    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM

    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir), local_files_only=True)
    cfg = OrreryConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_prelude_layers=0, num_trunk_layers=2,
        num_coda_layers=0, num_attention_heads=4, num_key_value_heads=2, head_dim=8, prelude_layer_types=[],
        trunk_layer_types=["gqa", "gqa"], coda_layer_types=[], use_loop_cond=False, use_engram=False,
        max_position_embeddings=512, bos_token_id=15, eos_token_id=2, pad_token_id=0, intra_doc_mask=True,
        tie_word_embeddings=True)
    torch.manual_seed(seed)
    model = OrreryForCausalLM(cfg)
    out = root / f"run-{seed}" / "hf"
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    return out


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory, tok_dir):
    return _make_checkpoint(tmp_path_factory.mktemp("ckpt"), tok_dir, seed=0)


def _shard_set(root: Path, tok_dir: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    langs = {"python": [(f"pkg/m{i}.py", f"def f{i}(x):\n    return x + {i}\n" * (8 + i)) for i in range(12)],
             "shell": [(f"bin/s{i}.sh", f"echo step {i}\nif [ -z \"$x\" ]; then exit {i}; fi\n" * (6 + i))
                       for i in range(12)]}
    files, shas = {}, {}
    for lang, docs in langs.items():
        name = f"gen-x-heldout_{lang}.jsonl"
        lines = [json.dumps({"text": t, "lang": lang, "path": p, "repo": f"r/{lang}", "sha1": hashlib.sha1(t.encode()).hexdigest(),
                             "license": "permissive"}) for p, t in docs]
        (root / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        files[f"heldout_{lang}.jsonl"] = name
        shas[name] = _sha(root / name)
    manifest = {"languages": sorted(langs), "heldout_files": files, "heldout_files_sha256": shas,
                "document_format": "<|file_sep|>{path}\n{code}<eos>", "file_sep_token_id": 15, "eos_token_id": 2,
                "dataset": "fixture", "format": "orrery-file-sep-v1", "generation": "gen-x",
                "tokenizer_json_sha256": _sha(tok_dir / "tokenizer.json")}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root / "manifest.json"


@pytest.fixture(scope="module")
def anchor_dir(tmp_path_factory, tok_dir):
    root = tmp_path_factory.mktemp("anchor")
    manifest = _shard_set(root / "shards", tok_dir)
    QB.build_anchor(manifest, root / "anchor", chars_per_language=1500, max_doc_chars=4000)
    return root / "anchor"


HE_ROWS = [
    {"task_id": "HumanEval/0", "entry_point": "add", "prompt": 'def add(a, b):\n    """Return a + b."""\n',
     "canonical_solution": "    return a + b\n",
     "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(-1, 1) == 0\n"},
    {"task_id": "HumanEval/1", "entry_point": "double", "prompt": 'def double(x):\n    """Return 2 * x."""\n',
     "canonical_solution": "    return 2 * x\n",
     "test": "def check(candidate):\n    assert candidate(4) == 8\n"},
    # an over-window prompt (much longer than the test window of 128 tokens)
    {"task_id": "HumanEval/2", "entry_point": "big", "prompt": "def big(x):\n    \"\"\"" + "spam eggs " * 300 + "\"\"\"\n",
     "canonical_solution": "    return x\n", "test": "def check(candidate):\n    assert candidate(3) == 3\n"},
]


def _evalsets(root: Path, rows=HE_ROWS) -> tuple[Path, Path]:
    d = root / "evalsets" / "humaneval_plus"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "problems.jsonl"
    f.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    entry = {"hf_dataset": "fixture/humanevalplus", "license": "apache-2.0", "path": "humaneval_plus/problems.jsonl",
             "revision": "0" * 40, "rows": len(rows), "sha256": _sha(f)}
    manifest = {"schema": "orrery-public-evals-v1", "sets": {"humaneval_plus": entry}}
    (root / "evalsets" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    committed = root / "committed_public_eval_manifest.json"
    committed.write_text(json.dumps(manifest), encoding="utf-8")
    return root / "evalsets", committed


def _stub_untrusted_exec(monkeypatch, *, stderr="stubbed", status="fail"):
    """Model samples are never executed in tests; trusted control programs run for real."""
    real = QB._run_programs
    seen = []

    def fake(items, settings, *, trusted):
        if trusted:
            return real(items, settings, trusted=True)
        seen.extend(items)
        return [QB.RM.ex.ExecResult(False, status, "", stderr, 0.0) for _ in items]

    monkeypatch.setattr(QB, "_run_programs", fake)
    return seen


# ------------------------------------------------------------------------------------------------------------------
def test_anchor_build_is_deterministic_verified_and_immutable(tmp_path, tok_dir):
    manifest = _shard_set(tmp_path / "shards", tok_dir)
    a = QB.build_anchor(manifest, tmp_path / "a", chars_per_language=1500, max_doc_chars=4000)
    b = QB.build_anchor(manifest, tmp_path / "b", chars_per_language=1500, max_doc_chars=4000)
    assert a["docs_sha256"] == b["docs_sha256"] and a["n_docs"] == b["n_docs"] > 0
    assert (tmp_path / "a" / QB.ANCHOR_DOCS).read_bytes() == (tmp_path / "b" / QB.ANCHOR_DOCS).read_bytes()
    assert set(a["per_language"]) == {"python", "shell"}
    # an identical rebuild into the same directory is a no-op; a different selection is refused
    assert QB.build_anchor(manifest, tmp_path / "a", chars_per_language=1500, max_doc_chars=4000)["docs_sha256"] == a["docs_sha256"]
    with pytest.raises(QB.BaselineError, match="immutable"):
        QB.build_anchor(manifest, tmp_path / "a", chars_per_language=900, max_doc_chars=4000)
    # another seed selects another slice
    assert QB.build_anchor(manifest, tmp_path / "c", chars_per_language=1500, max_doc_chars=4000, seed=7)["docs_sha256"] != a["docs_sha256"]
    # an edited documents file fails the content hash
    docs = tmp_path / "b" / QB.ANCHOR_DOCS
    docs.write_text(docs.read_text(encoding="utf-8").replace("return", "retrun", 1), encoding="utf-8", newline="\n")
    with pytest.raises(QB.BaselineError, match="differs from the anchor manifest"):
        QB.load_anchor(tmp_path / "b")
    # a held-out file that no longer matches the shard manifest is refused
    src = tmp_path / "shards" / "gen-x-heldout_shell.jsonl"
    src.write_text(src.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(QB.BaselineError, match="does not match the shard manifest"):
        QB.build_anchor(manifest, tmp_path / "d")


def test_anchor_rows_use_the_shard_framing_and_trainer_byte_accounting(anchor_dir, ckpt):
    from transformers import PreTrainedTokenizerFast

    from orrery.bpb import build_byte_length_table

    tok = PreTrainedTokenizerFast.from_pretrained(str(ckpt), local_files_only=True)
    anchor = QB.load_anchor(anchor_dir)
    doc = anchor.docs[0]
    ids = QB.encode_anchor_documents(tok, [doc], (15, "file_sep"))[0]
    assert ids[0] == 15 and ids[-1] == formats.EOS_ID and formats.BOS_ID not in ids
    assert tok.decode(ids[1:-1]) == f"{doc['path']}\n{doc['text']}"
    packed = QB.pack_anchor(tok, anchor, (15, "file_sep"), seq_len=64)
    for info in packed.values():
        assert info["rows"].shape[1] == 64 and info["rows_used"] == info["rows_available"] >= 2
        assert info["stream_tokens"] == info["rows_available"] * 64 + info["tail_tokens_dropped"]
    quick = QB.pack_anchor(tok, anchor, (15, "file_sep"), seq_len=64, max_rows_per_language=1)
    assert all(torch.equal(quick[k]["rows"], packed[k]["rows"][:1]) for k in packed)  # quick is a prefix of full
    model, tok2, _meta, _doc_start = QB.load_checkpoint(ckpt, torch.device("cpu"), torch.float32)
    table = QB._byte_table(tok2, model)
    res = QB.score_anchor_once(model, packed, torch.device("cpu"), batch_size=2, byte_table=table)
    plain = build_byte_length_table(tok2)
    for lang, info in packed.items():
        r = res["per_language"][lang]
        assert r["scored_tokens"] == info["rows_used"] * 63
        assert r["scored_bytes"] == int(plain[info["rows"][:, 1:]].sum())
        assert r["bpb"] == pytest.approx(r["nll_nats"] / (r["scored_bytes"] * math.log(2)))
    assert res["packed_doc_mask"] == [True]
    assert res["total"]["nll_nats"] == pytest.approx(sum(v["nll_nats"] for v in res["per_language"].values()))


def test_anchor_is_bitwise_identical_across_runs_and_replays_on_cpu_fp32(tmp_path, anchor_dir, ckpt):
    base = ["run", "--checkpoints", str(ckpt), "--anchor", str(anchor_dir), "--parts", "anchor", "--seq-len", "64",
            "--device", "cpu", "--dtype", "float32", "--threads", "1"]
    r1 = QB.main(base + ["--out-dir", str(tmp_path / "o1"), "--replay", "2"])[0]
    r2 = QB.main(base + ["--out-dir", str(tmp_path / "o2")])[0]
    a1, a2 = r1["anchor"], r2["anchor"]
    assert a1["total"]["nll_nats"] == a2["total"]["nll_nats"]  # exact, not approx
    assert a1["scored_rows_sha256"] == a2["scored_rows_sha256"] and a1["docs_sha256"] == a2["docs_sha256"]
    for lang in a1["per_language"]:
        assert a1["per_language"][lang]["nll_nats"] == a2["per_language"][lang]["nll_nats"]
    assert a1["replay"]["n"] == 2 and a1["replay"]["bitwise_identical_total_nll"] is True
    assert a1["replay"]["bitwise_identical_per_language_nll"] is True and a1["replay"]["bpb_range"] == 0.0
    assert r1["numeric_mode"]["autocast"] == "none" and r1["numeric_mode"]["param_dtypes"] == ["float32"]


def test_receipt_schema_end_to_end(tmp_path, monkeypatch, anchor_dir, ckpt):
    evalsets, committed = _evalsets(tmp_path)
    # the stubbed executor reports a traceback that names a local file: it must not reach samples.jsonl
    local_file = tmp_path / "w" / "main.py"
    seen = _stub_untrusted_exec(monkeypatch, stderr=f'Traceback:\n  File "{local_file}", line 3\n')
    out = tmp_path / "out"
    receipts = QB.main([
        "run", "--checkpoints", str(ckpt), "--anchor", str(anchor_dir), f"--out-dir={out}", "--quick",
        "--suites", "humaneval_plus", "--evalsets-root", str(evalsets), "--public-eval-manifest", str(committed),
        "--seq-len", "64", "--window", "128", "--max-new-tokens", "8", "--device", "cpu", "--allow-unsandboxed-exec",
        "--execution-environment", "test-box", "--workers", "1"])
    r = receipts[0]
    label = r["checkpoint"]["label"]
    assert label == "run-0"
    on_disk = json.loads((out / f"{label}.baseline.json").read_text(encoding="utf-8"))
    assert on_disk["schema"] == QB.SCHEMA and (out / f"{label}.baseline.md").is_file()
    for key in ("checkpoint", "environment", "command", "mode", "settings", "numeric_mode", "anchor", "pass_at_1",
                "gold_span_bpb", "controls", "eval_datasets", "timings", "peak_rss_bytes", "samples_file"):
        assert key in on_disk, key
    c = on_disk["checkpoint"]
    assert c["weights_sha256"]["model.safetensors"] == _sha(ckpt / "model.safetensors")
    assert c["config_sha256"] == _sha(ckpt / "config.json")
    assert c["tokenizer_sha256"]["tokenizer.json"] == _sha(ckpt / "tokenizer.json")
    assert c["document_start"] == [15, "file_sep"] and "commit" in on_disk["environment"]
    assert c["training_progress"]["step"] is None  # unknown stays unknown
    assert on_disk["anchor"]["tokenizer_matches_shard_tokenizer"] is True
    assert on_disk["anchor"]["seq_len"] == 64 and on_disk["anchor"]["rows_per_language_limit"] == 2
    # pass@1: explicit denominator including the over-window problem, which is never generated
    s = on_disk["pass_at_1"]["suites"]["humaneval_plus"]
    assert s["status"] == "ok" and s["problems_selected"] == s["problems_scored"] == 3
    assert s["over_window"]["problems"] == 1 and s["over_window"]["names"] == ["HumanEval/2"]
    assert s["over_window"]["denominator"] == QB.RM.OVER_WINDOW_DENOMINATOR and s["problems_generated"] == 2 and len(seen) == 2
    assert s["pass_at_1"]["n"] == 3 and {"rate", "ci_lo", "ci_hi"} <= set(s["pass_at_1"])
    assert s["parse"]["measured"] is True and s["parse"]["n"] == 2
    assert set(s["stop_behavior"]) >= {"ended_by", "eos_rate", "stop_string_rate", "output_limit_rate", "immediate_eos"}
    assert s["dataset"]["sha256"] == _sha(evalsets / "humaneval_plus" / "problems.jsonl")
    # gold-span: the over-window item is excluded and counted, the rest scored
    g = on_disk["gold_span_bpb"]["suites"]["humaneval_plus"]
    assert g["status"] == "ok" and g["n_items"] == 2 and g["over_window_excluded"] == 1 and g["bpb"] > 0
    # the likelihood eval's contract / identity / comparability are reused and fail closed on a non-frozen export
    gb = on_disk["gold_span_bpb"]
    assert gb["contract"]["ok"] is False and gb["contract"]["errors"]
    assert gb["decontamination"]["numbers_usable"] is False and gb["comparability"]["comparable"] is False
    gold_fingerprint = gb["identity"]["model"]["weights"]["weights_fingerprint"]
    assert gold_fingerprint["weights_sha256"] == c["weights_fingerprint"]["weights_sha256"]
    # controls ran for real: canonical solutions pass, the deliberate wrong answers fail
    ctl = on_disk["controls"]["humaneval_plus"]
    assert ctl["result"] == "passed" and ctl["ok"] is True and ctl["canonical"]["passed"] == 3
    assert ctl["canonical"]["via"] == {"assemble": 3} and ctl["negative"]["caught"] == 3
    # validity is gated on the controls, and recorded with the execution environment
    assert s["controls"] == "passed" and s["valid"] is True and on_disk["pass_at_1"]["valid_suites"] == ["humaneval_plus"]
    assert s["execution_environment"] == "test-box" and on_disk["settings"]["execution_environment"] == "test-box"
    assert on_disk["settings"]["execution_backend"].startswith("native-unsandboxed") and on_disk["infra_errors"] == 0
    gen = on_disk["pass_at_1"]["generation_config"]
    assert gen["do_sample"] is False and gen["num_beams"] == 1 and gen["repetition_penalty"] == 1.0
    assert gen["no_repeat_ngram_size"] == 0 and gen["min_length"] == 0 and gen["eos_token_id"] == [2, 15]
    assert c["bos_token_id"] == 15 and on_disk["anchor"]["training_overlap"]["status"] == "unverified"
    md = (out / f"{label}.baseline.md").read_text(encoding="utf-8")
    assert "valid (controls)" in md and "yes (passed)" in md and "`test-box`" in md
    # raw samples preserve the input ids: <|file_sep|> opener, no <bos>, budget never above the window
    rows = [json.loads(x) for x in (out / label / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    for row in rows:
        assert row["prompt_ids"][0] == 15 and formats.BOS_ID not in row["prompt_ids"][:1]
        assert len(row["new_ids"]) <= 8
        if row["status"] != "over_window":
            assert row["prompt_len"] + len(row["new_ids"]) <= 128
    over = [row for row in rows if row["status"] == "over_window"]
    assert len(over) == 1 and over[0]["budget"] == 0 and over[0]["new_ids"] == []
    executed = [row for row in rows if row["status"] != "over_window"]
    assert all(row["redacted_fields"] == ["stderr_tail"] for row in executed)
    # no local absolute path leaks into the receipt, the samples or the command line (incl. --out-dir=PATH)
    samples_text = (out / label / "samples.jsonl").read_text(encoding="utf-8")
    for text in (json.dumps(on_disk), samples_text):
        assert str(tmp_path) not in text and str(tmp_path).replace("\\", "/") not in text
        assert str(tmp_path).replace("\\", "\\\\") not in text
    assert any(a.startswith("--out-dir=<WORK>/") for a in on_disk["command"])
    assert "<local diagnostic redacted>" not in json.dumps(on_disk)
    assert json.loads((out / "baseline_index.json").read_text(encoding="utf-8"))["anchor_comparable"] is True


def test_controls_catch_a_broken_reference_and_a_weak_test(tmp_path):
    rows = [dict(HE_ROWS[0]),
            {**HE_ROWS[1], "canonical_solution": "    return 3 * x\n"},             # broken reference: must be reported
            {**HE_ROWS[1], "task_id": "HumanEval/9", "test": "def check(candidate):\n    pass\n"}]  # weak test
    problems = QB.humaneval_plus_problems(rows)
    settings = QB.ExecSettings(True, None, 15.0, 30.0, 2)
    res = QB.run_controls({"humaneval_plus": problems}, settings)["humaneval_plus"]
    assert res["status"] == "ok" and res["result"] == "failed" and res["ok"] is False
    assert res["canonical"]["passed"] == 2 and [f["id"] for f in res["canonical"]["failed"]] == ["HumanEval/1"]
    assert res["negative"]["survivors"] == ["HumanEval/9"] and res["negative"]["caught"] == 2
    assert QB.suite_validity({"humaneval_plus": res}, "humaneval_plus", QB.PARTS)[:2] == ("failed", False)


def test_controls_and_suites_are_unmeasured_without_an_execution_permission(tmp_path, monkeypatch, ckpt):
    problems = QB.humaneval_plus_problems(HE_ROWS[:1])
    settings = QB.ExecSettings(False, None, 15.0, 30.0, 1)
    ctl = QB.run_controls({"humaneval_plus": problems}, settings)["humaneval_plus"]
    assert ctl["status"] == "UNMEASURED" and ctl["result"] == "not run" and "not probed" in ctl["reason"]
    model, tok, _m, doc_start = QB.load_checkpoint(ckpt, torch.device("cpu"), torch.float32)
    entry = QB.evaluate_suite(model, tok, problems, device=torch.device("cpu"), doc_start=doc_start, window=128,
                              max_new_tokens=4, settings=settings, sink=[])
    assert entry["status"] == "UNMEASURED" and "pass_at_1" not in entry


@pytest.mark.parametrize("remaining,requested,expected", [
    (0, 96, 0), (-5, 96, 0), (1, 96, 1), (7, 96, 7), (8, 96, 8), (500, 96, 96), (100, 1, 1), (1, 1, 1)])
def test_strict_generation_budget(remaining, requested, expected):
    window = 2048
    budget, rem = QB.strict_generation_budget(window, window - remaining, requested)
    assert budget == expected and rem == remaining
    assert budget <= max(0, remaining) and budget <= requested
    assert (window - remaining) + budget <= window or budget == 0


def test_strict_generation_budget_refuses_nonsense():
    with pytest.raises(ValueError):
        QB.strict_generation_budget(2048, 10, 0)
    with pytest.raises(ValueError):
        QB.strict_generation_budget(0, 10, 5)


def test_greedy_complete_respects_the_window(ckpt):
    model, tok, _m, doc_start = QB.load_checkpoint(ckpt, torch.device("cpu"), torch.float32)
    ids = QB.encode_document_prompt(tok, "def f(x):\n    return", doc_start, path="a.py")
    over = QB.greedy_complete(model, tok, ids, device=torch.device("cpu"), window=len(ids), max_new_tokens=50, stops=(),
                              skip_leading_newlines=False)
    assert over["status"] == "over_window" and over["new_ids"] == [] and over["budget"] == 0
    tight = QB.greedy_complete(model, tok, ids, device=torch.device("cpu"), window=len(ids) + 3, max_new_tokens=50,
                               stops=(), skip_leading_newlines=False)
    assert tight["budget"] == 3 and len(tight["new_ids"]) <= 3
    assert tight["ended_by"] in ("window", "eos", "file_sep")
    one = QB.greedy_complete(model, tok, ids, device=torch.device("cpu"), window=2048, max_new_tokens=1, stops=(),
                             skip_leading_newlines=False)
    assert len(one["new_ids"]) <= 1 and one["ended_by"] in ("length", "eos", "file_sep")


def test_framing_other_than_file_sep_is_refused(tok_dir):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir), local_files_only=True)
    assert QB.require_file_sep_framing(tok, (15, "file_sep")) == (15, "file_sep")
    for bad in (None, (None, "file_sep-literal"), (1, "bos"), (16, "file_sep")):
        with pytest.raises(QB.BaselineError):
            QB.require_file_sep_framing(tok, bad)


def test_edited_export_fails_the_freeze_check(tmp_path):
    evalsets, committed = _evalsets(tmp_path)
    path, meta = QB.resolve_suite_dataset("humaneval_plus", evalsets_root=evalsets, public_manifest=committed)
    assert meta["sha256"] == _sha(path) and meta["revision"] == "0" * 40
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(HE_ROWS[0]) + "\n")
    with pytest.raises(QB.BaselineError, match="freeze check failed"):
        QB.resolve_suite_dataset("humaneval_plus", evalsets_root=evalsets, public_manifest=committed)
    repo_path, repo_meta = QB.resolve_suite_dataset("bash_suite", evalsets_root=None, public_manifest=committed)
    assert repo_meta["registry_id"] == "repo:orrery-zero/eval/multilang/bash_suite.jsonl" and repo_path.is_file()


def test_hand_suites_and_multipl_e_rows_build_problems():
    rows = QB._read_jsonl(QB.REPO_ROOT / "orrery-zero" / "eval" / "multilang" / "bash_suite.jsonl")[:2]
    probs = QB.multilang_problems(rows, "bash_suite", "sh", has_canonical=True)
    assert probs[0].canonical_program.startswith(rows[0]["prompt"]) and probs[0].gold == (rows[0]["prompt"], rows[0]["canonical"])
    assert "__orrery_wrong_answer__" in probs[0].negative_program and probs[0].path.endswith(".sh")
    mpe = [{"name": "HumanEval_0_x", "language": "cpp", "prompt": "int f() {\n", "tests": "}\nint main() { return f() == 1 ? 0 : 1; }\n",
            "stop_tokens": ["\n}"]}]
    p = QB.multilang_problems(mpe, "multipl_e_cpp", "cpp", has_canonical=False)[0]
    assert p.canonical_program is None and p.gold is None and p.parse_mode == "compile"
    assert p.used_completion("  return 1;\n}\nint g() {}") == "  return 1;"
    assert p.assemble("  return 1;\n}\nextra") == "int f() {\n  return 1;\n}\nint main() { return f() == 1 ? 0 : 1; }\n"


def test_repetition_stats():
    looped = QB.repetition_stats([5, 6, 7, 8] * 10, "x = 1\nx = 1\nx = 1\n")
    assert looped["repetitive"] is True and looped["rep4"] > 0.8 and looped["dup_line_ratio"] == pytest.approx(2 / 3)
    fresh = QB.repetition_stats(list(range(40)), "a\nb\n")
    assert fresh["repetitive"] is False and fresh["rep4"] == 0.0
    assert QB.repetition_stats([1, 2], "")["rep4"] is None


def test_index_reports_replay_snr_for_two_checkpoints(tmp_path, tok_dir, anchor_dir, ckpt):
    other = _make_checkpoint(tmp_path, tok_dir, seed=1)
    QB.main(["run", "--checkpoints", str(ckpt), str(other), "--anchor", str(anchor_dir), "--parts", "anchor",
             "--replay", "2", "--seq-len", "64", "--out-dir", str(tmp_path / "o"), "--threads", "1"])
    index = json.loads((tmp_path / "o" / "baseline_index.json").read_text(encoding="utf-8"))
    assert index["anchor_comparable"] is True and len(index["checkpoints"]) == 2
    snr = index["replay_snr"]["metrics"]["anchor_bpb"]
    assert snr["zero_noise"] is True and snr["signal"] > 0  # fp32 CPU replays are exact; two random models differ
    labels = {c["label"] for c in index["checkpoints"]}
    assert labels == {"run-0", "run-1"}


# ------------------------------------------------------------------------------------------------------------------
# review fixes (B1-B3, S1-S7, NITs)
# ------------------------------------------------------------------------------------------------------------------
def test_colliding_labels_get_unique_samples_files(tmp_path, monkeypatch, tok_dir):
    """B1: two checkpoints whose directories give the same label never share <out>/<label>/samples.jsonl."""
    a = _make_checkpoint(tmp_path / "A", tok_dir, seed=0)
    b = _make_checkpoint(tmp_path / "B", tok_dir, seed=1)
    b_same = tmp_path / "B" / "run-0" / "hf"
    b_same.parent.mkdir(parents=True)
    b.rename(b_same)  # .../A/run-0/hf and .../B/run-0/hf: both label "run-0"
    evalsets, committed = _evalsets(tmp_path, rows=HE_ROWS[:2])
    _stub_untrusted_exec(monkeypatch)
    out = tmp_path / "out"
    receipts = QB.main(["run", "--checkpoints", str(a), str(b_same), "--parts", "pass1", "--suites", "humaneval_plus",
                        "--evalsets-root", str(evalsets), "--public-eval-manifest", str(committed), "--window", "128",
                        "--max-new-tokens", "4", "--out-dir", str(out), "--allow-unsandboxed-exec", "--workers", "1"])
    labels = [r["checkpoint"]["label"] for r in receipts]
    assert len(set(labels)) == 2 and all(lab.startswith("run-0-") for lab in labels)
    paths = [r["samples_file"]["path"] for r in receipts]
    assert len(set(paths)) == 2
    for r in receipts:
        assert _sha(out / r["samples_file"]["path"]) == r["samples_file"]["sha256"]
        assert (out / f"{r['checkpoint']['label']}.baseline.json").is_file()
    assert not (out / "run-0").exists()
    with pytest.raises(QB.BaselineError, match="listed twice"):
        QB.assign_labels([a, a], [QB.checkpoint_identity(a)] * 2)


def test_negative_controls_count_only_real_failures(monkeypatch):
    """B3: a negative is caught only by fail/compile_error; MultiPL-E (no references) is partial; neither is valid."""
    problems = QB.humaneval_plus_problems(HE_ROWS[:2])
    settings = QB.ExecSettings(True, None, 15.0, 30.0, 1)
    monkeypatch.setattr(QB, "toolchain", lambda lang, s: QB.RM.ex.Toolchain(True, "stub", "stub", {}))

    def runner(neg_statuses):
        def fake(items, settings, *, trusted):
            assert trusted
            n_canon = len(items) - len(neg_statuses)
            ok = [QB.RM.ex.ExecResult(True, "pass", "", "", 0.0)] * n_canon
            return ok + [QB.RM.ex.ExecResult(st == "pass", st, "", "", 0.0) for st in neg_statuses]
        return fake

    for bad in ("infra_error", "timeout", "skipped_toolchain"):
        monkeypatch.setattr(QB, "_run_programs", runner(["fail", bad]))
        res = QB.run_controls({"humaneval_plus": problems}, settings)["humaneval_plus"]
        assert res["result"] == "failed" and res["negative"]["caught"] == 1
        assert res["negative"]["inconclusive"] == [{"id": "HumanEval/1", "status": bad}]
        assert res["infra_errors"] == (1 if bad == "infra_error" else 0)
    monkeypatch.setattr(QB, "_run_programs", runner(["compile_error", "fail"]))
    assert QB.run_controls({"humaneval_plus": problems}, settings)["humaneval_plus"]["result"] == "passed"
    mpe = QB.multilang_problems([{"name": "HumanEval_0_x", "language": "cpp", "prompt": "int f() {\n",
                                  "tests": "}\nint main() { return f() == 1 ? 0 : 1; }\n", "stop_tokens": ["\n}"]}],
                                "multipl_e_cpp", "cpp", has_canonical=False)
    monkeypatch.setattr(QB, "_run_programs", runner(["fail"]))
    ctl = QB.run_controls({"multipl_e_cpp": mpe}, settings)
    assert ctl["multipl_e_cpp"]["result"] == "partial" and ctl["multipl_e_cpp"]["ok"] is False
    assert QB.suite_validity(ctl, "multipl_e_cpp", QB.PARTS)[:2] == ("partial", False)
    assert QB.suite_validity(ctl, "multipl_e_cpp", ("pass1",))[:2] == ("not run", False)


def test_intra_doc_mask_with_a_different_bos_is_refused(tmp_path, tok_dir, ckpt):
    """S1: an intra_doc_mask model whose bos_token_id is not the <|file_sep|> opener is out of regime."""
    bad = tmp_path / "bad"
    shutil.copytree(ckpt, bad)
    cfg = json.loads((bad / "config.json").read_text(encoding="utf-8"))
    cfg["bos_token_id"] = 1  # the opener stays <|file_sep|> (recorded), so only the mask/opener mismatch is wrong
    cfg["document_start"] = {"id": 15, "kind": "file_sep"}
    (bad / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(QB.BaselineError, match="bos_token_id=1"):
        QB.load_checkpoint(bad, torch.device("cpu"), torch.float32)
    QB.refuse_intra_doc_start_mismatch(type("C", (), {"intra_doc_mask": False, "bos_token_id": 1})(), (15, "file_sep"))


def test_training_overlap_needs_a_matching_training_manifest(tmp_path, anchor_dir):
    """S2: unverified without a training manifest, disjoint only when generation and split hashes match."""
    anchor = QB.load_anchor(anchor_dir)
    assert anchor.manifest["training_overlap"]["same_shard_set_train_split"].startswith("unverified")  # fixture: no split
    src = {**anchor.manifest["source"], "heldout_repo_list_sha256": "a" * 64, "split_manifest_sha256": "b" * 64}
    split_anchor = QB.Anchor({**anchor.manifest, "source": src, "training_overlap": QB.anchor_overlap_basis(src)},
                             anchor.manifest_sha256, anchor.docs)
    assert split_anchor.manifest["training_overlap"]["same_shard_set_train_split"] == "disjoint by repo split"
    assert QB.training_overlap(split_anchor, None)["status"] == "unverified"
    match = tmp_path / "train_manifest.json"
    match.write_text(json.dumps({"generation": src["generation"], "heldout_repo_list_sha256": "a" * 64,
                                 "split_manifest_sha256": "b" * 64}), encoding="utf-8")
    ok = QB.training_overlap(split_anchor, match)
    assert ok["status"] == "disjoint by repo split" and ok["training_manifest"]["sha256"] == _sha(match)
    other = tmp_path / "cloud_manifest.json"
    other.write_text(json.dumps({"generation": "gen-cloud", "heldout_repo_list_sha256": "a" * 64,
                                 "split_manifest_sha256": "c" * 64}), encoding="utf-8")
    mism = QB.training_overlap(split_anchor, other)
    assert mism["status"] == "mismatch" and "generation" in mism["reason"]
    assert QB.training_overlap(anchor, match)["status"] == "unverified"  # the anchor itself records no split


def test_row_hash_includes_the_shape():
    """S3: the same token stream cut at another seq_len never shares a row hash."""
    stream = torch.arange(128, dtype=torch.long)
    assert QB.rows_sha256(stream.view(2, 64)) != QB.rows_sha256(stream.view(4, 32))
    assert QB.rows_sha256(stream.view(2, 64)) == QB.rows_sha256(stream.clone().view(2, 64))


def test_compare_refuses_non_comparable_receipts(tmp_path, anchor_dir, ckpt):
    """S4: receipts from different invocations compare only with equal keys (seq_len, backend, numeric mode, rows)."""
    base = ["run", "--checkpoints", str(ckpt), "--anchor", str(anchor_dir), "--parts", "anchor", "--threads", "1"]
    r64 = QB.main(base + ["--seq-len", "64", "--out-dir", str(tmp_path / "a")])[0]
    r64b = QB.main(base + ["--seq-len", "64", "--out-dir", str(tmp_path / "b")])[0]
    r32 = QB.main(base + ["--seq-len", "32", "--out-dir", str(tmp_path / "c")])[0]
    same = QB.compare_receipts([r64, r64b])
    assert same["refused"] == 0 and same["pairs"][0]["anchor"]["status"] == "comparable"
    assert same["pairs"][0]["anchor"]["delta_bpb"] == 0.0
    diff = QB.compare_receipts([r64, r32])
    assert diff["refused"] == 1 and diff["pairs"][0]["anchor"]["status"] == "refused"
    assert {"seq_len", "scored_rows_sha256"} <= set(diff["pairs"][0]["anchor"]["differs"])
    other_backend = json.loads(json.dumps(r64b))
    other_backend["numeric_mode"]["intra_doc_backend"]["resolved"] = "flex"
    assert set(QB.compare_receipts([r64, other_backend])["pairs"][0]["anchor"]["differs"]) == {"intra_doc_backend"}
    files = [tmp_path / d / "run-0.baseline.json" for d in ("a", "c")]
    assert QB.cli(["compare", "--receipts", *map(str, files), "--out", str(tmp_path / "cmp.json")]) == QB.EXIT_REFUSED
    assert json.loads((tmp_path / "cmp.json").read_text(encoding="utf-8"))["refused"] == 1
    files = [tmp_path / d / "run-0.baseline.json" for d in ("a", "b")]
    assert QB.cli(["compare", "--receipts", *map(str, files)]) == 0


def test_greedy_decoding_ignores_the_checkpoint_generation_config(tmp_path, ckpt):
    """S5: a checkpoint's generation_config.json (penalties, n-gram bans, min lengths, suppressed tokens) is replaced at
    load time, so it cannot change the greedy path; a model whose config was altered afterwards is refused."""
    from transformers import GenerationConfig

    model, tok, _meta, doc_start = QB.load_checkpoint(ckpt, torch.device("cpu"), torch.float32)
    ids = QB.encode_document_prompt(tok, "def f(x):\n    return", doc_start, path="a.py")
    stop = set(QB.generation_stop_ids(tok))
    manual = []
    seq = list(ids)
    with torch.no_grad():
        for _ in range(12):
            nxt = int(model(input_ids=torch.tensor([seq])).logits[0, -1].argmax())
            manual.append(nxt)
            seq.append(nxt)
            if nxt in stop:
                break
    hostile = tmp_path / "hostile"
    shutil.copytree(ckpt, hostile)
    GenerationConfig(repetition_penalty=50.0, no_repeat_ngram_size=1, min_new_tokens=12,
                     suppress_tokens=sorted(set(manual))).save_pretrained(hostile)
    model2, tok2, meta2, _doc_start2 = QB.load_checkpoint(hostile, torch.device("cpu"), torch.float32)
    assert meta2["generation_config_replaced"]["repetition_penalty"] == 50.0
    got = QB.greedy_complete(model2, tok2, ids, device=torch.device("cpu"), window=2048, max_new_tokens=12, stops=(),
                             skip_leading_newlines=False)
    assert got["new_ids"] == manual
    model2.generation_config.repetition_penalty = 50.0
    with pytest.raises(QB.BaselineError, match="clean greedy"):
        QB.greedy_complete(model2, tok2, ids, device=torch.device("cpu"), window=2048, max_new_tokens=4, stops=(),
                           skip_leading_newlines=False)


MBPP_ROWS = [
    {"task_id": 7, "prompt": "Write a function to add two numbers.", "code": "def add2(a, b):\n    return a + b\n",
     "test": "assert add2(1, 2) == 3\nassert add2(0, 0) == 0\n", "test_list": ["assert add2(1, 2) == 3"],
     "test_imports": []},
    {"task_id": 8, "prompt": "Write a function to add two numbers via a helper.",
     "code": "def _h(x):\n    return x\n\ndef add3(a, b):\n    return _h(a) + b\n",
     "test": "assert add3(1, 2) == 3\nassert add3(2, 2) == 4\n", "test_list": ["assert add3(1, 2) == 3"],
     "test_imports": []},
]


def test_python_references_go_through_the_model_assembly():
    """S6: a completion-shaped reference is assembled exactly like model output and must pass that way."""
    he = QB.humaneval_plus_problems(HE_ROWS[:2])
    for p, row in zip(he, HE_ROWS[:2], strict=True):
        reference = (row["prompt"] + row["canonical_solution"])[len(p.prompt):]
        assert p.canonical_via == "assemble" and p.canonical_program == p.assemble(reference)
    mb = QB.mbpp_plus_problems(MBPP_ROWS)
    assert mb[0].canonical_via == "assemble" and mb[0].canonical_program == mb[0].assemble(MBPP_ROWS[0]["code"].strip())
    assert mb[1].canonical_via.startswith("raw:") and "_h" in mb[1].canonical_program
    res = QB.run_controls({"mbpp_plus": mb}, QB.ExecSettings(True, None, 15.0, 30.0, 2))["mbpp_plus"]
    assert res["result"] == "passed" and res["canonical"]["via"] == {"assemble": 1, "raw": 1}
    assert res["negative"]["caught"] == 2


def test_public_eval_check_fails_on_the_wrong_root_and_repo_suites_are_pinned(tmp_path, monkeypatch):
    """S7: decon.check_public_eval_file refuses a non-evalsets entry; the repo suites verify against a pinned hash."""
    with pytest.raises(QB.DECON.EvalFreezeError, match="not the public eval root"):
        QB.DECON.check_public_eval_file("repo:orrery-zero/eval/multilang/bash_suite.jsonl", registry_path=QB.REGISTRY_PATH)
    evalsets, committed = _evalsets(tmp_path)
    path, digest = QB.DECON.check_public_eval_file("evalsets:humaneval_plus/problems.jsonl", registry_path=QB.REGISTRY_PATH,
                                                   root_dir=evalsets, public_manifest=committed)
    assert digest == _sha(path)
    _path, meta = QB.resolve_suite_dataset("powershell_suite", evalsets_root=None, public_manifest=committed)
    assert meta["sha256_lf"] == QB.REPO_SUITE_SHA256_LF["powershell_suite"]
    monkeypatch.setitem(QB.REPO_SUITE_SHA256_LF, "bash_suite", "0" * 64)
    with pytest.raises(QB.BaselineError, match="pinned"):
        QB.resolve_suite_dataset("bash_suite", evalsets_root=None, public_manifest=committed)


def test_execution_environment_label_grants_nothing(monkeypatch):
    base = ["run", "--checkpoints", "x", "--out-dir", "o", "--parts", "pass1"]
    with pytest.raises(SystemExit):
        QB._parse_args(base + ["--execution-environment", "disposable-gcp-vm"])
    with pytest.raises(SystemExit):
        QB._parse_args(base + ["--execution-environment", "../bad label", "--allow-unsandboxed-exec"])
    args = QB._parse_args(base + ["--execution-environment", "disposable-gcp-vm", "--allow-unsandboxed-exec"])
    assert args.execution_environment == "disposable-gcp-vm"


def test_isolation_scope_restores_the_environment(monkeypatch):
    s = QB.ExecSettings(False, "wsl", 1.0, 1.0, 1)
    with QB.isolation_scope(s):
        assert os.environ["ORRERY_EXEC_ISOLATION"] == "wsl"
    assert "ORRERY_EXEC_ISOLATION" not in os.environ
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "auto")
    with QB.isolation_scope(QB.ExecSettings(True, None, 1.0, 1.0, 1)):
        assert "ORRERY_EXEC_ISOLATION" not in os.environ
    assert os.environ["ORRERY_EXEC_ISOLATION"] == "auto"


def test_portable_argv_and_compile_outcome(tmp_path):
    argv = QB.portable_argv(["run", f"--out-dir={tmp_path}", str(tmp_path), "--quick", "--x=plain"])
    assert str(tmp_path) not in " ".join(argv) and argv[1].startswith("--out-dir=<WORK>/") and argv[-1] == "--x=plain"
    R = QB.RM.ex.ExecResult
    assert QB.compile_outcome(R(False, "compile_error", "", "", 0.0)) is False
    assert QB.compile_outcome(R(False, "timeout", "", "[compile timeout] cc1plus", 0.0)) is False
    assert QB.compile_outcome(R(False, "timeout", "", "", 0.0)) is True  # the compiled program ran out of time
    assert QB.compile_outcome(R(False, "timeout", "", "[isolation wall limit] x", 0.0)) is None
    assert QB.compile_outcome(R(False, "infra_error", "", "", 0.0)) is None
    assert QB.compile_outcome(R(True, "pass", "", "", 0.0)) is True


def test_plan_without_a_full_anchor_row_is_a_clear_error(tmp_path, anchor_dir, ckpt):
    with pytest.raises(QB.BaselineError, match="no anchor language has a full row"):
        QB.main(["run", "--checkpoints", str(ckpt), "--anchor", str(anchor_dir), "--parts", "anchor", "--plan",
                 "--seq-len", "1000000", "--out-dir", str(tmp_path / "p")])


def test_build_anchor_refuses_an_incomplete_directory(tmp_path, tok_dir):
    manifest = _shard_set(tmp_path / "shards", tok_dir)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / QB.ANCHOR_MANIFEST).write_text("", encoding="utf-8")  # claimed by a build that never finished
    with pytest.raises(QB.BaselineError, match="incomplete anchor"):
        QB.build_anchor(manifest, tmp_path / "a", chars_per_language=1500, max_doc_chars=4000)


def test_infra_errors_make_the_cli_exit_non_zero(tmp_path, monkeypatch, ckpt):
    evalsets, committed = _evalsets(tmp_path, rows=HE_ROWS[:1])
    _stub_untrusted_exec(monkeypatch, status="infra_error")
    code = QB.cli(["run", "--checkpoints", str(ckpt), "--parts", "pass1", "--suites", "humaneval_plus",
                   "--evalsets-root", str(evalsets), "--public-eval-manifest", str(committed), "--window", "128",
                   "--max-new-tokens", "4", "--out-dir", str(tmp_path / "o"), "--allow-unsandboxed-exec"])
    assert code == QB.EXIT_INFRA
    receipt = json.loads((tmp_path / "o" / "run-0.baseline.json").read_text(encoding="utf-8"))
    assert receipt["infra_errors"] == 1 and receipt["pass_at_1"]["suites"]["humaneval_plus"]["valid"] is False


def test_gold_decontamination_reuses_the_frozen_registry_suite(tmp_path, monkeypatch):
    """S8: gold documents are checked by likelihood_code_eval's contract + RegistryDecontaminator (fails closed)."""
    from import_external import decon as D

    monkeypatch.setattr(D, "required_eval_keys", lambda: frozenset())
    suite_file = QB.REPO_ROOT / "orrery-zero" / "eval" / "multilang" / "bash_suite.jsonl"
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"schema": "orrery-eval-registry-v1", "entries": [
        {"id": QB.LC.GOLD_SET_REGISTRY_IDS["bash_suite"], "path": str(suite_file), "kind": "jsonl", "lang": "shell"}]}),
        encoding="utf-8")
    problems = {"bash_suite": QB.load_suite("bash_suite", suite_file, limit=3)}
    rec = QB.gold_decontamination(problems, {"bash_suite": suite_file}, check=True, freeze_path=None,
                                  ack_unavailable=False, registry_path=reg)
    assert rec["contract"]["ok"] is True and rec["contract"]["gold_sets"]["bash_suite"]["matches_freeze"] is True
    assert rec["decontamination"]["sets"]["bash_suite"]["blocked"] == 3 and rec["decontamination"]["numbers_usable"]
    # a scored file that differs from the frozen one fails closed: no filter, numbers not usable
    edited = tmp_path / "bash_suite.jsonl"
    edited.write_bytes(suite_file.read_bytes() + b"\n")
    bad = QB.gold_decontamination(problems, {"bash_suite": edited}, check=True, freeze_path=None,
                                  ack_unavailable=False, registry_path=reg)
    assert bad["contract"]["ok"] is False and bad["decontamination"]["numbers_usable"] is False
    assert QB.gold_decontamination(problems, {"bash_suite": suite_file}, check=False, freeze_path=None,
                                   ack_unavailable=False, registry_path=reg)["decontamination"].startswith("not checked")


def test_labels_that_differ_only_in_case_do_not_share_a_file(tmp_path):
    """Cycle 2 #1: ``run-0`` and ``RUN-0`` name one file on a case-insensitive file system, so they collide."""
    a, b = tmp_path / "A" / "run-0" / "hf", tmp_path / "B" / "RUN-0" / "hf"
    idents = [{"label": "run-0", "weights_fingerprint": {"weights_sha256": "a" * 64}},
              {"label": "RUN-0", "weights_fingerprint": {"weights_sha256": "b" * 64}}]
    labels = QB.assign_labels([a, b], idents)
    assert len({lab.casefold() for lab in labels}) == 2
    assert labels == ["run-0-aaaaaaaa", "RUN-0-bbbbbbbb"]
    # a derived label may not take a name another checkpoint has, in any case
    idents3 = [{"label": "x", "weights_fingerprint": {"weights_sha256": "c" * 64}},
               {"label": "X", "weights_fingerprint": {"weights_sha256": "c" * 64}},
               {"label": "X-CCCCCCCC", "weights_fingerprint": {"weights_sha256": "d" * 64}}]
    labels3 = QB.assign_labels([tmp_path / "1", tmp_path / "2", tmp_path / "3"], idents3)
    assert len({lab.casefold() for lab in labels3}) == 3


def _pass1_run(out: Path, ckpt: Path, evalsets: Path, committed: Path, *extra: str) -> int:
    return QB.cli(["run", "--checkpoints", str(ckpt), "--parts", "pass1", "controls", "--suites", "humaneval_plus",
                   "--evalsets-root", str(evalsets), "--public-eval-manifest", str(committed), "--window", "128",
                   "--max-new-tokens", "4", "--out-dir", str(out), "--allow-unsandboxed-exec", "--workers", "1", *extra])


@pytest.mark.parametrize("status,field", [("infra_error", "infra_errors"), ("skipped_toolchain", "toolchain_skipped")])
def test_harness_failures_in_model_samples_make_the_suite_invalid_and_not_comparable(tmp_path, monkeypatch, ckpt,
                                                                                    status, field):
    """Cycle 2 #2: controls run and pass, yet a suite whose model samples hit infra_error / skipped_toolchain is invalid,
    and compare refuses it."""
    evalsets, committed = _evalsets(tmp_path, rows=HE_ROWS[:2])
    _stub_untrusted_exec(monkeypatch, status="fail")
    assert _pass1_run(tmp_path / "ok1", ckpt, evalsets, committed) == 0
    assert _pass1_run(tmp_path / "ok2", ckpt, evalsets, committed) == 0
    _stub_untrusted_exec(monkeypatch, status=status)
    code = _pass1_run(tmp_path / "bad", ckpt, evalsets, committed)
    bad = json.loads((tmp_path / "bad" / "run-0.baseline.json").read_text(encoding="utf-8"))
    suite = bad["pass_at_1"]["suites"]["humaneval_plus"]
    assert bad["controls"]["humaneval_plus"]["result"] == "passed" and suite["controls"] == "passed"
    assert suite[field] == 2 and suite["valid"] is False and status.split("_")[0] in suite["validity_reason"]
    assert code == (QB.EXIT_INFRA if status == "infra_error" else QB.EXIT_INCOMPLETE)
    assert bad["suites_unavailable"] == ([] if status == "infra_error" else ["humaneval_plus"])
    files = {d: str(tmp_path / d / "run-0.baseline.json") for d in ("ok1", "ok2", "bad")}
    assert QB.cli(["compare", "--receipts", files["ok1"], files["ok2"]]) == 0
    assert QB.cli(["compare", "--receipts", files["ok1"], files["bad"], "--out", str(tmp_path / "c.json")]) == QB.EXIT_REFUSED
    cmp = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    assert cmp["pairs"][0]["pass_at_1"]["humaneval_plus"]["status"] == "refused"
    # an older receipt that still says valid is refused all the same
    bad_valid = json.loads(json.dumps(bad))
    bad_valid["pass_at_1"]["suites"]["humaneval_plus"]["valid"] = True
    ok1 = json.loads(Path(files["ok1"]).read_text(encoding="utf-8"))
    assert QB.compare_receipts([ok1, bad_valid])["refused"] == 1


def test_a_missing_suite_fails_the_run_and_keeps_a_path_free_reason(tmp_path, ckpt):
    """Cycle 2 #3: a requested suite whose dataset is missing (or fails its freeze check) exits non-zero; the receipt
    keeps a reason; a detail that named a local path is redacted as a whole and replaced by a path-free summary."""
    _evalsets(tmp_path, rows=HE_ROWS[:1])
    committed = tmp_path / "committed_public_eval_manifest.json"
    missing = tmp_path / "no-such-evalsets"
    assert _pass1_run(tmp_path / "o", ckpt, missing, committed) == QB.EXIT_INCOMPLETE
    text = (tmp_path / "o" / "run-0.baseline.json").read_text(encoding="utf-8")
    r = json.loads(text)
    assert r["suites_unavailable"] == ["humaneval_plus"]
    entry = r["pass_at_1"]["suites"]["humaneval_plus"]
    assert entry["status"] == "UNMEASURED" and entry["valid"] is False
    assert r["eval_datasets"]["humaneval_plus"]["status"] == "UNMEASURED"
    reason = entry["reason"]
    assert reason.startswith("humaneval_plus: dataset missing or failed its freeze check")
    assert str(tmp_path) not in text and str(tmp_path).replace("\\", "/") not in text
    assert str(tmp_path).replace("\\", "\\\\") not in text


def test_pass1_comparability_key_covers_time_limits_workers_and_toolchain(tmp_path, monkeypatch, ckpt):
    """Cycle 2 #4: wall-clock limits, parallelism and the toolchain version can turn a pass into a fail."""
    evalsets, committed = _evalsets(tmp_path, rows=HE_ROWS[:1])
    _stub_untrusted_exec(monkeypatch, status="fail")
    assert _pass1_run(tmp_path / "a", ckpt, evalsets, committed) == 0
    assert _pass1_run(tmp_path / "b", ckpt, evalsets, committed, "--timeout", "3", "--compile-timeout", "7") == 0
    ra, rb = (json.loads((tmp_path / d / "run-0.baseline.json").read_text(encoding="utf-8")) for d in "ab")
    differs = QB.compare_receipts([ra, rb])["pairs"][0]["pass_at_1"]["humaneval_plus"]["differs"]
    assert {"timeout", "compile_timeout"} <= set(differs)
    for field, value in (("workers", 9), ("toolchain", "Python 0.0.0")):
        rc = json.loads(json.dumps(ra))
        rc["pass_at_1"]["suites"]["humaneval_plus"][field] = value
        assert set(QB.compare_receipts([ra, rc])["pairs"][0]["pass_at_1"]["humaneval_plus"]["differs"]) == {field}


def test_compare_with_nothing_comparable_exits_non_zero(tmp_path, ckpt):
    """Cycle 2 #5: two receipts with no measured part in common compare nothing, which is not a pass."""
    evalsets, committed = _evalsets(tmp_path, rows=HE_ROWS[:1])
    for d in ("a", "b"):  # no execution permission: the suite is UNMEASURED, nothing else was asked for
        QB.main(["run", "--checkpoints", str(ckpt), "--parts", "pass1", "--suites", "humaneval_plus", "--evalsets-root",
                 str(evalsets), "--public-eval-manifest", str(committed), "--window", "128", "--max-new-tokens", "4",
                 "--out-dir", str(tmp_path / d)])
    files = [str(tmp_path / d / "run-0.baseline.json") for d in "ab"]
    assert QB.cli(["compare", "--receipts", *files, "--out", str(tmp_path / "c.json")]) == QB.EXIT_REFUSED
    cmp = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    assert cmp["refused"] == 0 and cmp["comparable"] == 0


def test_anchor_id_depends_on_document_content_and_order_only(tmp_path, tok_dir):
    """Cycle 2 #8: the same documents read from a reordered held-out file give the same anchor id; where each sat is
    kept in the manifest (doc_sources), outside the hashed rows."""
    import random

    m = _shard_set(tmp_path / "shards", tok_dir)
    a = QB.build_anchor(m, tmp_path / "a1", chars_per_language=1500, max_doc_chars=4000)
    man = json.loads(m.read_text(encoding="utf-8"))
    for fname in man["heldout_files"].values():
        p = tmp_path / "shards" / fname
        lines = p.read_text(encoding="utf-8").splitlines()
        random.Random(1).shuffle(lines)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        man["heldout_files_sha256"][fname] = _sha(p)
    m.write_text(json.dumps(man), encoding="utf-8")
    b = QB.build_anchor(m, tmp_path / "a2", chars_per_language=1500, max_doc_chars=4000)
    assert a["anchor_id"] == b["anchor_id"]
    assert [d["source_line"] for d in a["doc_sources"]] != [d["source_line"] for d in b["doc_sources"]]
    row = json.loads((tmp_path / "a1" / QB.ANCHOR_DOCS).read_text(encoding="utf-8").splitlines()[0])
    assert "source_file" not in row and "source_line" not in row


def test_stderr_is_redacted_before_it_is_cut(monkeypatch):
    """Cycle 3: a tail cut from a diagnostic can start inside a path (``athanq<sep>AppData...``), past anything that marks
    it as a path; the whole tail is redacted first and only then cut, and a blanked tail stays blanked."""
    from orrery import artifact_paths as ap

    monkeypatch.setenv("USERNAME", "someone-else")
    monkeypatch.setattr(ap.tempfile, "gettempdir", lambda: "/qb-neutral-temp")
    sep = chr(92)
    tb = ("Traceback (most recent call last):\n  File \"C:" + sep + "Users" + sep + "nathanq" + sep + "proj" + sep
          + "tmpab12" + sep + "main.py\", line 3, in <module>\n    assert f(1) == 2\nAssertionError\n")
    cut = tb[tb.index("athanq"):]
    assert ap.portable_value(cut, QB.REPO_ROOT) == cut  # the cut alone names the user, yet looks like no path
    assert QB.redacted_tail(tb, len(cut)) == QB.REDACTED_DIAGNOSTIC
    assert QB.redacted_tail(tb, 5) == QB.REDACTED_DIAGNOSTIC
    assert QB.redacted_tail("AssertionError: assert f(1) == 2", 14) == "assert f(1) == 2"[-14:]
    assert QB.redacted_tail(None, 10) == ""


@pytest.mark.parametrize("lang", ["ps1", "py"])
def test_pwsh_crash_banner_baseline_count_preserves_grading_and_sample_records(monkeypatch, lang):
    from dataclasses import replace

    ex = QB.RM.ex
    banner = ex._PWSH_CRASH_BANNER
    template = QB.humaneval_plus_problems(HE_ROWS[:1])[0]
    problems = [replace(template, pid=str(i), exec_lang=lang, parse_mode="none") for i in range(6)]
    monkeypatch.setattr(QB, "toolchain", lambda *_: ex.Toolchain(True, "stub", None, {}))
    monkeypatch.setattr(QB, "encode_document_prompt", lambda *_a, **_kw: [15, 8])
    generation = dict(status="generated", ended_by="length", new_ids=[8], text="x", raw_text="x",
                      seconds=0.1, prompt_len=2, budget=1, remaining=4, requested=1)
    def run(results):
        generated = iter([dict(generation) for _ in range(5)] +
                         [{**generation, "status": QB.RM.STATUS_OVER_WINDOW, "ended_by": "over_window"}])
        monkeypatch.setattr(QB, "greedy_complete", lambda *_a, **_kw: next(generated))
        calls = []
        def execute(items, settings, *, trusted):
            assert trusted is False
            calls.append(items)
            return results
        monkeypatch.setattr(QB, "_run_programs", execute)
        samples = []
        entry = QB.evaluate_suite(None, None, problems, device=None, doc_start=(15, "file_sep"), window=6,
                                  max_new_tokens=1, settings=QB.ExecSettings(True, None, 1, 1, 1),
                                  sink=samples, progress=lambda _: None)
        assert len(calls) == 1 and len(calls[0]) == 5 and len(samples) == 6
        return entry, samples

    results = [ex.ExecResult(False, ex.STATUS_FAIL, "", banner, 0.1),
               ex.ExecResult(False, ex.STATUS_FAIL, banner, "", 0.1),
               ex.ExecResult(False, ex.STATUS_FAIL, "", "ordinary failure", 0.1),
               ex.ExecResult(False, ex.STATUS_INFRA_ERROR, "", banner, 0.1),
               ex.ExecResult(True, ex.STATUS_PASS, "", banner, 0.1)]
    entry, samples = run(results)
    plain, _ = run([res._replace(stderr_tail="ordinary failure") for res in results])
    if lang == "ps1":
        assert entry["pwsh_crash_banner_fails"] == 1 and plain["pwsh_crash_banner_fails"] == 0
    else:
        assert "pwsh_crash_banner_fails" not in entry
    for field in ("status", "counts", "passed", "pass_at_1", "problems_scored", "infra_errors",
                  "toolchain_skipped", "over_window", "problems_generated"):
        assert entry[field] == plain[field]
    assert entry["passed"] == 1 and entry["problems_scored"] == 6 and entry["infra_errors"] == 1
    assert all("pwsh_crash_banner_fails" not in row for row in samples)
    receipt = {"pass_at_1": {"suites": {"fixture": entry}}}
    baseline = {"pass_at_1": {"suites": {"fixture": plain}}}
    assert QB.pass1_comparability_key(receipt, "fixture") == QB.pass1_comparability_key(baseline, "fixture")


def test_pwsh_crash_banner_markdown_is_optional_and_contains_only_the_count():
    r = dict(schema=QB.SCHEMA, created_utc="fixture", mode="quick", evaluated_window=128,
             config_max_position_embeddings=512, peak_rss_bytes=0, timings={},
             checkpoint=dict(label="fixture", weights_sha256={}, config_sha256="hash", tokenizer_sha256={},
                             training_progress=dict(step=1, global_tokens=2, source="fixture")),
             environment=dict(torch="fixture", transformers="fixture", device="cpu", dtype="float32"),
             numeric_mode=dict(autocast="none", torch_threads=1, intra_doc_backend={}),
             settings=dict(execution_backend="fixture", execution_environment="fixture"),
             pass_at_1=dict(suites={}, max_new_tokens=8, window=128, framing="fixture"))
    suite = dict(status="UNMEASURED", reason="fixture", problems_selected=1, exec_language="ps1")
    r["pass_at_1"]["suites"]["powershell_suite"] = suite
    old = QB.render_markdown(r)
    assert "crash-banner failures" not in old
    suite["pwsh_crash_banner_fails"] = 0
    assert "PowerShell crash-banner failures (powershell_suite): 0" in QB.render_markdown(r)
    suite["pwsh_crash_banner_fails"] = 2
    shown = QB.render_markdown(r)
    assert "PowerShell crash-banner failures (powershell_suite): 2" in shown
    assert "informational; counted in the sample failures" in shown
    assert QB.RM.ex._PWSH_CRASH_BANNER not in shown
    suite["exec_language"] = "py"
    assert QB.render_markdown(r) == old
