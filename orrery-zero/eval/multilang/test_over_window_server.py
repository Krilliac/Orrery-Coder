"""F07: the llama-server generator applies the same strict budget when an evaluation window is given."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import run_multilang_eval as rme  # noqa: E402
from llama_fake_server import FakeLlamaServer  # noqa: E402
from orrery.tests.test_export_hf_qwen3 import tok_dir  # noqa: E402,F401  (fixture)


def _args(url, tok, **kw):
    base = dict(server_url=url, tokenizer_dir=tok, data_manifest=None, temperature=0.0, top_p=0.95, n_samples=1,
                seed=7, max_new_tokens=32, server_timeout=10.0, backend="llamacpp-server", context_window=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_server_budget_is_strict_and_over_window_skips_the_request(tok_dir):
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir), local_files_only=True)
    plen = len(tok("hello world", add_special_tokens=True)["input_ids"])
    with FakeLlamaServer("ok") as srv:
        gen, _ = rme.build_generator(_args(srv.url, tok_dir, context_window=plen + 5))
        assert gen("hello world", [], 0) == ["ok"]
        assert srv.requests[-1]["n_predict"] == 5
        n_before = len(srv.requests)
        gen, _ = rme.build_generator(_args(srv.url, tok_dir, context_window=plen))
        assert gen("hello world", [], 0) == [rme.OVER_WINDOW]
        assert len(srv.requests) == n_before
        gen, _ = rme.build_generator(_args(srv.url, tok_dir, context_window=plen + 100, max_new_tokens=1))
        gen("hello world", [], 0)
        assert srv.requests[-1]["n_predict"] == 1


def test_server_backend_without_a_context_window_only_bounds_the_request(tok_dir):
    with FakeLlamaServer("ok") as srv:
        gen, _ = rme.build_generator(_args(srv.url, tok_dir, context_window=None, max_new_tokens=7))
        assert gen("hello world", [], 0) == ["ok"]
        assert srv.requests[-1]["n_predict"] == 7
