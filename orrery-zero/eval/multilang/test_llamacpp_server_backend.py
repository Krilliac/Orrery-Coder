"""C13-B: the llama-server generate adapter of the multilang eval (fake local server, no network, no model)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_multilang_eval as rme  # noqa: E402
from llama_fake_server import FakeLlamaServer  # noqa: E402
from orrery.tests.test_export_hf_qwen3 import tok_dir  # noqa: E402,F401  (fixture)


def _args(url, tok, **kw):
    base = dict(server_url=url, tokenizer_dir=tok, data_manifest=None, temperature=0.0, top_p=0.95, n_samples=1,
                seed=7, max_new_tokens=32, server_timeout=10.0, backend="llamacpp-server")
    base.update(kw)
    return SimpleNamespace(**base)


def test_client_sends_ids_without_prompt_cache_and_returns_content():
    with FakeLlamaServer("936") as srv:
        out = rme.LlamaServerClient(srv.url).complete([1, 2, 3], n_predict=8, stops=["\n", ""], seed=3, temperature=0.0, top_p=0.9)
    assert out["content"] == "936"
    req = srv.requests[0]
    assert req["cache_prompt"] is False and req["prompt"] == [1, 2, 3] and req["stop"] == ["\n"] and req["n_predict"] == 8


def test_anti_cache_fires_when_server_reports_fewer_prompt_tokens():
    with FakeLlamaServer("x", prompt_n_delta=-1) as srv:
        with pytest.raises(rme.AntiCacheViolation, match="sent 3 prompt tokens but the server evaluated 2"):
            rme.LlamaServerClient(srv.url).complete([1, 2, 3], n_predict=4, stops=[], seed=0, temperature=0.0, top_p=1.0)


def test_anti_cache_fires_when_server_reports_extra_tokens_or_no_count_or_conflict():
    with FakeLlamaServer("x", prompt_n_delta=1) as srv:
        with pytest.raises(rme.AntiCacheViolation):
            rme.LlamaServerClient(srv.url).complete([1, 2], n_predict=4, stops=[], seed=0, temperature=0.0, top_p=1.0)
    with FakeLlamaServer("x", fields=()) as srv:
        with pytest.raises(rme.AntiCacheViolation, match="no timings.prompt_n"):
            rme.LlamaServerClient(srv.url).complete([1, 2], n_predict=4, stops=[], seed=0, temperature=0.0, top_p=1.0)
    with pytest.raises(rme.AntiCacheViolation, match="conflicting"):
        rme.reported_prompt_tokens({"timings": {"prompt_n": 5}, "tokens_evaluated": 4})
    # tokens_evaluated is the TOTAL prompt length even on a cache hit, so on its own it must void the run
    with pytest.raises(rme.AntiCacheViolation, match="no timings.prompt_n"):
        rme.reported_prompt_tokens({"tokens_evaluated": 4})
    with FakeLlamaServer("x", fields=("tokens_evaluated",)) as srv:
        with pytest.raises(rme.AntiCacheViolation, match="no timings.prompt_n"):
            rme.LlamaServerClient(srv.url).complete([1, 2], n_predict=4, stops=[], seed=0, temperature=0.0, top_p=1.0)
    assert rme.reported_prompt_tokens({"timings": {"prompt_n": 4}, "tokens_evaluated": 4}) == 4
    # a cache hit: prompt_n shrinks, cache_n/tokens_cached report the reused prefix, tokens_evaluated stays the total
    with pytest.raises(rme.AntiCacheViolation, match="cached"):
        rme.reported_prompt_tokens({"timings": {"prompt_n": 1, "cache_n": 3}, "tokens_evaluated": 4})


def test_client_refuses_non_http_urls():
    for bad in ("file:///etc/passwd", "ftp://x", "127.0.0.1:8080", ""):
        with pytest.raises(ValueError, match="http"):
            rme.LlamaServerClient(bad)


def test_server_generator_tokenizes_like_the_hf_path_and_returns_server_text(tok_dir):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir), local_files_only=True)
    with FakeLlamaServer("    return a + b") as srv:
        generate, meta = rme.build_server_generator(_args(srv.url, tok_dir))
        got = generate("def add(a, b):\n", ["\ndef "], 4, path="add.py")
    assert got == ["    return a + b"] and meta["backend"] == "llamacpp-server" and meta["cache_prompt"] is False
    req = srv.requests[0]
    assert req["prompt"] == tok("def add(a, b):\n", add_special_tokens=True)["input_ids"] and req["seed"] == 7 + 4
    assert req["temperature"] == 0.0 and req["stop"] == ["\ndef "]


def test_server_generator_propagates_anti_cache_violation(tok_dir):
    with FakeLlamaServer("x", prompt_n_delta=-2) as srv:
        generate, _ = rme.build_server_generator(_args(srv.url, tok_dir))
        with pytest.raises(rme.AntiCacheViolation):
            generate("x = 1\n", [], 0)


def test_server_generator_requires_url_and_tokenizer_and_greedy_single_sample(tok_dir):
    with pytest.raises(SystemExit):
        rme.build_server_generator(_args(None, tok_dir))
    with pytest.raises(SystemExit):
        rme.build_server_generator(_args("http://127.0.0.1:1", None))
    with pytest.raises(SystemExit):
        rme.build_server_generator(_args("http://127.0.0.1:1", tok_dir, n_samples=3))


def test_main_end_to_end_with_server_backend_scores_the_returned_completions(tmp_path, tok_dir):
    prob = {"name": "py_add", "language": "py", "prompt": "def add(a, b):\n", "stop_tokens": ["\ndef "],
            "tests": "assert add(2, 3) == 5\n"}
    bad = dict(prob, name="py_add_bad", tests="assert add(2, 3) == 6\n")
    (tmp_path / "py.jsonl").write_text("\n".join(json.dumps(x) for x in (prob, bad)) + "\n")
    out = tmp_path / "report.json"
    with FakeLlamaServer("    return a + b\n") as srv:
        report = rme.main(["--backend", "llamacpp-server", "--server-url", srv.url, "--tokenizer-dir", str(tok_dir),
                           "--langs", "py", "--data-dir", str(tmp_path), "--workers", "1", "--timeout", "30",
                           "--allow-unsandboxed-exec", "--out", str(out)])
    assert report["mode"] == "model" and report["model_meta"]["backend"] == "llamacpp-server"
    entry = report["results"]["py"]
    assert entry["status"] == "ok" and entry["pass_at_1"] == 0.5 and entry["counts"]["pass"] == 1
    assert len(srv.requests) == 2


def test_main_refuses_a_completions_cache_with_the_server_backend(tmp_path, tok_dir):
    with pytest.raises(SystemExit, match="completions-cache"):
        rme.main(["--backend", "llamacpp-server", "--server-url", "http://127.0.0.1:1", "--tokenizer-dir", str(tok_dir),
                  "--langs", "py", "--completions-cache", str(tmp_path / "c.jsonl"), "--out", str(tmp_path / "r.json")])


def test_server_prompts_match_hf_prompts_when_the_checkpoint_config_records_document_start(tmp_path, tok_dir):
    from orrery.document_prompts import encode_document_prompt, resolve_checkpoint_doc_start
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir), local_files_only=True)
    sep = tok.get_vocab()["<|file_sep|>"]
    assert resolve_checkpoint_doc_start(tok, None) is None  # unmarked tokenizer: nothing but the config can say
    cfg = tmp_path / "ckpt"
    cfg.mkdir()
    (cfg / "config.json").write_text(json.dumps({"document_start": {"id": sep, "kind": "file_sep"}}), encoding="utf-8")
    # what the HF path computes: recorded=meta["document_start"] taken from the same config
    hf_start = resolve_checkpoint_doc_start(tok, None, recorded={"id": sep, "kind": "file_sep"})
    expect = encode_document_prompt(tok, "def add(a, b):\n", hf_start, path="")
    plain = tok("def add(a, b):\n", add_special_tokens=True)["input_ids"]
    assert expect != plain and expect[0] == sep
    with FakeLlamaServer("x") as srv:
        for cc in (cfg, cfg / "config.json"):
            generate, meta = rme.build_server_generator(_args(srv.url, tok_dir, checkpoint_config=cc))
            generate("def add(a, b):\n", [], 0)
            assert srv.requests[-1]["prompt"] == expect
            assert meta["doc_start_id"] == sep and meta["doc_start_kind"] == "file_sep"
        generate, meta = rme.build_server_generator(_args(srv.url, tok_dir))  # no record: plain, and the receipt says so
        assert meta["doc_start_kind"] == "plain" and meta["doc_start_id"] is None


def test_checkpoint_config_without_document_start_or_missing_file(tmp_path, tok_dir):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    assert rme.load_recorded_document_start(tmp_path) is None
    with pytest.raises(SystemExit, match="does not exist"):
        rme.load_recorded_document_start(tmp_path / "nope")
