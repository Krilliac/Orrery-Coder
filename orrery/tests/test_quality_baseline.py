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


def _stub_untrusted_exec(monkeypatch):
    """Model samples are never executed in tests; trusted control programs run for real."""
    real = QB._run_programs
    seen = []

    def fake(items, settings, *, trusted):
        if trusted:
            return real(items, settings, trusted=True)
        seen.extend(items)
        return [QB.RM.ex.ExecResult(False, "fail", "", "stubbed", 0.0) for _ in items]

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
    seen = _stub_untrusted_exec(monkeypatch)
    out = tmp_path / "out"
    receipts = QB.main([
        "run", "--checkpoints", str(ckpt), "--anchor", str(anchor_dir), "--out-dir", str(out), "--quick",
        "--suites", "humaneval_plus", "--evalsets-root", str(evalsets), "--public-eval-manifest", str(committed),
        "--seq-len", "64", "--window", "128", "--max-new-tokens", "8", "--device", "cpu", "--allow-unsandboxed-exec",
        "--workers", "1"])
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
    assert s["over_window"] == 1 and s["problems_generated"] == 2 and len(seen) == 2
    assert s["pass_at_1"]["n"] == 3 and {"rate", "ci_lo", "ci_hi"} <= set(s["pass_at_1"])
    assert s["parse"]["measured"] is True and s["parse"]["n"] == 2
    assert set(s["stop_behavior"]) >= {"ended_by", "eos_rate", "stop_string_rate", "output_limit_rate", "immediate_eos"}
    assert s["dataset"]["sha256"] == _sha(evalsets / "humaneval_plus" / "problems.jsonl")
    # gold-span: the over-window item is excluded and counted, the rest scored
    g = on_disk["gold_span_bpb"]["suites"]["humaneval_plus"]
    assert g["status"] == "ok" and g["n_items"] == 2 and g["over_window_excluded"] == 1 and g["bpb"] > 0
    # controls ran for real: canonical solutions pass, the deliberate wrong answers fail
    ctl = on_disk["controls"]["humaneval_plus"]
    assert ctl["ok"] is True and ctl["canonical"]["passed"] == 3 and ctl["negative"]["failed"] == 3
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
    # no local absolute path leaks into the receipt
    assert str(tmp_path) not in json.dumps(on_disk) and str(tmp_path).replace("\\", "/") not in json.dumps(on_disk)
    assert json.loads((out / "baseline_index.json").read_text(encoding="utf-8"))["anchor_comparable"] is True


def test_controls_catch_a_broken_reference_and_a_weak_test(tmp_path):
    rows = [dict(HE_ROWS[0]),
            {**HE_ROWS[1], "canonical_solution": "    return 3 * x\n"},             # broken reference: must be reported
            {**HE_ROWS[1], "task_id": "HumanEval/9", "test": "def check(candidate):\n    pass\n"}]  # weak test
    problems = QB.humaneval_plus_problems(rows)
    settings = QB.ExecSettings(True, None, 15.0, 30.0, 2)
    res = QB.run_controls({"humaneval_plus": problems}, settings)["humaneval_plus"]
    assert res["status"] == "ok" and res["ok"] is False
    assert res["canonical"]["passed"] == 2 and [f["id"] for f in res["canonical"]["failed"]] == ["HumanEval/1"]
    assert res["negative"]["survivors"] == ["HumanEval/9"] and res["negative"]["failed"] == 2


def test_controls_and_suites_are_unmeasured_without_an_execution_permission(tmp_path, monkeypatch, ckpt):
    problems = QB.humaneval_plus_problems(HE_ROWS[:1])
    settings = QB.ExecSettings(False, None, 15.0, 30.0, 1)
    ctl = QB.run_controls({"humaneval_plus": problems}, settings)["humaneval_plus"]
    assert ctl["status"] == "UNMEASURED" and "not probed" in ctl["reason"]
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
