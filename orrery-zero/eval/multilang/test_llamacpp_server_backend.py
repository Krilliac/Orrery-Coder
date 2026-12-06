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
        with pytest.raises(rme.AntiCacheViolation, match="no prompt-token count"):
            rme.LlamaServerClient(srv.url).complete([1, 2], n_predict=4, stops=[], seed=0, temperature=0.0, top_p=1.0)
    with pytest.raises(rme.AntiCacheViolation, match="conflicting"):
        rme.reported_prompt_tokens({"timings": {"prompt_n": 5}, "tokens_evaluated": 4})
    assert rme.reported_prompt_tokens({"tokens_evaluated": 4}) == 4  # the older top-level field alone is accepted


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
