"""Tests for the E1 harness: prompt stripping/reassembly, statistics, and bpb windowing."""
from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_e1_harness as H  # noqa: E402

TOKENIZER_DIR = REPO_ROOT.parent.parent / "orrery-zero" / "tokenizer" / "tok32k_code_v2"
needs_tok = pytest.mark.skipif(not (TOKENIZER_DIR / "tokenizer.json").is_file(), reason="tok32k_code_v2 not available")

HE_PROMPTS = [
    'def add(a, b):\n    """Add two numbers.\n\n    >>> add(1, 2)\n    3\n    """\n',
    'from typing import List\n\n\ndef has_close(nums: List[float], t: float) -> bool:\n    """ Check if close.\n    >>> has_close([1.0], 0.5)\n    False\n    """\n',
    'def f(s):\n    """Return s reversed."""\n',
]
COMPLETIONS = [
    "\n    return a + b\n\n\ndef main():\n    pass\n",
    "\n    return any(abs(x - t) < 1 for x in nums)\n\nif __name__ == '__main__':\n    pass\n",
    "    return s[::-1]\n\nassert f('ab') == 'ba'\n",  # model omitted the newline
]


def _task(prompt: str, ep: str) -> dict:
    return {"id": "t", "benchmark": "humaneval", "prompt": prompt, "entry_point": ep}


@needs_tok
@pytest.mark.parametrize("prompt", HE_PROMPTS)
def test_stripped_prompt_does_not_end_in_newline_token(prompt):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(str(TOKENIZER_DIR))
    legacy = tok.encode(H.generation_prompt(_task(prompt, "f")), add_special_tokens=False)
    stripped_text = H.generation_prompt(_task(prompt, "f"), strip_prompt_tail=True)
    assert stripped_text == prompt.rstrip() and not stripped_text.endswith(("\n", " "))
    stripped = tok.encode(stripped_text, add_special_tokens=False)
    # legacy prompt ends with a bare newline token, a boundary the tokenizer never produces before an indent
    assert tok.decode([legacy[-1]]).endswith("\n")
    # stripped prompt: last token carries no newline/indent, and the model's own "\n    ..." continues cleanly
    assert "\n" not in tok.decode([stripped[-1]])
    cont = tok.encode(stripped_text + "\n    return x", add_special_tokens=False)
    assert cont[: len(stripped)] == stripped
    assert any(t.startswith("\n") and t.strip(" ") == "\n" for t in (tok.decode([i]) for i in cont[len(stripped):]))
    # merged newline+indent token exists in the continuation (the token the legacy prompt made unreachable)
    assert "\n   " in "".join(tok.decode([i]) for i in cont[len(stripped): len(stripped) + 1])


@needs_tok
@pytest.mark.parametrize("prompt,completion", list(zip(HE_PROMPTS, COMPLETIONS)))
def test_reassembled_code_parses(prompt, completion):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(str(TOKENIZER_DIR))
    task = _task(prompt, "f")
    gen_prompt = H.generation_prompt(task, strip_prompt_tail=True)
    ids = tok.encode(gen_prompt + completion, add_special_tokens=False)
    round_trip = tok.decode(ids)  # tokenizer round trip keeps the text intact
    assert round_trip == gen_prompt + completion
    src = H.assemble_candidate_source(task, completion, strip_prompt_tail=True)
    assert src.startswith(prompt.rstrip() + "\n")
    tree = ast.parse(src)
    assert any(isinstance(n, ast.FunctionDef) for n in tree.body)
    # stop markers still cut the trailing top-level code
    assert "def main" not in src and "__main__" not in src and "assert " not in src.split('"""')[-1]


def test_legacy_assembly_is_unchanged_when_flag_off():
    task = _task(HE_PROMPTS[0], "add")
    assert H.assemble_candidate_source(task, "    return a + b\n\n\ndef main():\n    pass\n") == HE_PROMPTS[0] + "    return a + b\n\n"
    assert H.generation_prompt(task) == HE_PROMPTS[0]
    assert H._truncate_at_stop_markers("\n    x\n\ndef y") == "\n    x\n"


def test_assemble_adds_newline_and_indent_only_when_missing():
    task = _task(HE_PROMPTS[2], "f")
    a = H.assemble_candidate_source(task, "\n    return s\n", strip_prompt_tail=True)
    b = H.assemble_candidate_source(task, "    return s\n", strip_prompt_tail=True)
    c = H.assemble_candidate_source(task, "return s\n", strip_prompt_tail=True)
    assert a == b == c == HE_PROMPTS[2].rstrip() + "\n    return s\n"
    for src in (a, b, c):
        ast.parse(src)


def test_mbpp_prompt_is_stripped():
    row = {"task_id": 1, "prompt": "Add numbers.", "code": "def add(a, b):\n    return a + b\n", "test_list": ["assert add(1, 2) == 3"], "test_imports": []}
    prompt, header, ep = H._build_mbpp_prompt(row)
    task = {"id": "m", "benchmark": "mbpp_sanitized", "prompt": prompt, "header_prefix": header, "entry_point": ep}
    assert prompt.endswith("\n") and not H.generation_prompt(task, True).endswith("\n")
    src = H.assemble_candidate_source(task, "\n    return a + b\n", strip_prompt_tail=True)
    assert src == "# Task: Add numbers.\ndef add(a, b):\n    return a + b\n"
    ast.parse(src)


def test_fenced_completion_extracted_in_strip_mode():
    row = {"task_id": 11, "prompt": "Add numbers.", "code": "def add(a, b):\n    return a + b\n", "test_list": ["assert add(1, 2) == 3"], "test_imports": []}
    prompt, header, ep = H._build_mbpp_prompt(row)
    task = {"id": "m", "benchmark": "mbpp_sanitized", "prompt": prompt, "header_prefix": header, "entry_point": ep}
    fenced = "\n```python\ndef add(a, b):\n    return a + b\n```\nExplanation text.\n"
    legacy = H.assemble_candidate_source(task, fenced.lstrip("\n"))
    stripped = H.assemble_candidate_source(task, fenced, strip_prompt_tail=True)
    ast.parse(stripped)
    assert "```" not in stripped and stripped == legacy
    # also for a HumanEval-style task whose fenced block does not redefine the header
    he = _task(HE_PROMPTS[2], "f")
    src = H.assemble_candidate_source(he, "\n```python\ndef f(s):\n    return s[::-1]\n```\n", strip_prompt_tail=True)
    ast.parse(src)
    assert "```" not in src


def test_strip_mode_indents_body_after_leading_newline():
    row = {"task_id": 11, "prompt": "Add numbers.", "code": "def add(a, b):\n    return a + b\n", "test_list": ["assert add(1, 2) == 3"], "test_imports": []}
    prompt, header, ep = H._build_mbpp_prompt(row)
    task = {"id": "m", "benchmark": "mbpp_sanitized", "prompt": prompt, "header_prefix": header, "entry_point": ep}
    legacy = H.assemble_candidate_source(task, "return a + b\n")
    stripped = H.assemble_candidate_source(task, "\nreturn a + b\n", strip_prompt_tail=True)
    ast.parse(stripped)
    assert stripped == legacy
    assert "\n    return a + b" in stripped
    he = _task(HE_PROMPTS[2], "f")
    src = H.assemble_candidate_source(he, "\nreturn s[::-1]\n", strip_prompt_tail=True)
    tree = ast.parse(src)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "f"][0]
    assert any(isinstance(n, ast.Return) for n in ast.walk(fn))
    assert src == H.assemble_candidate_source(he, "return s[::-1]\n")
    # a completion with its own indentation is untouched
    own = H.assemble_candidate_source(he, "\n    return s[::-1]\n", strip_prompt_tail=True)
    assert own == src


def test_wilson_interval_known_values():
    r = H.wilson_interval(5, 10)
    assert (r["passed"], r["n"], r["rate"]) == (5, 10, 0.5)
    assert r["ci_lo"] == pytest.approx(0.236593, abs=1e-5) and r["ci_hi"] == pytest.approx(0.763407, abs=1e-5)
    z = H.wilson_interval(0, 10)
    assert z["ci_lo"] == 0.0 and z["ci_hi"] == pytest.approx(0.277534, abs=1e-5)
    full = H.wilson_interval(164, 164)
    assert full["ci_hi"] == 1.0 and full["ci_lo"] == pytest.approx(0.977, abs=1e-3)
    assert H.wilson_interval(0, 0) == {"passed": 0, "n": 0, "rate": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}


def test_pass_at_k_known_values():
    assert H.unbiased_pass_at_k(20, 0, 1) == 0.0
    assert H.unbiased_pass_at_k(20, 20, 10) == 1.0
    assert H.unbiased_pass_at_k(20, 5, 1) == pytest.approx(0.25)
    assert H.unbiased_pass_at_k(20, 1, 10) == pytest.approx(0.5)
    assert H.unbiased_pass_at_k(5, 2, 2) == pytest.approx(1.0 - math.comb(3, 2) / math.comb(5, 2))
    assert H.unbiased_pass_at_k(10, 8, 5) == 1.0  # n - c < k


class _Out:
    def __init__(self, logits):
        self.logits = logits


class _TinyLM(torch.nn.Module):
    def __init__(self, vocab: int, ctx: int):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(vocab, 8)
        self.head = torch.nn.Linear(8, vocab)
        self.config = type("C", (), {"max_position_embeddings": ctx})()
        self.input_lens: list[int] = []

    def forward(self, input_ids, use_cache=False):
        self.input_lens.append(int(input_ids.shape[1]))
        return _Out(self.head(self.emb(input_ids)))


@needs_tok
def test_score_bpb_uses_requested_window(tmp_path):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(str(TOKENIZER_DIR))
    docs = tmp_path / "docs.jsonl"
    text = "\n".join(f"def func_{i}(x):\n    return x + {i}" for i in range(80))
    docs.write_text(json.dumps({"text": text}) + "\n", encoding="utf-8")
    n_tok = len(tok.encode(text, add_special_tokens=False)) + 1
    assert n_tok > 200

    dev = torch.device("cpu")
    model = _TinyLM(len(tok), ctx=4096)
    r = H.score_bpb(model, tok, docs, device=dev, max_seq_len=64)
    assert r["max_seq_len"] == 64 and r["requested_max_seq_len"] == 64 and not r["window_clamped"]
    assert max(model.input_lens) == 63 == r["max_input_len_used"]  # legacy: window-1 inputs
    assert len(model.input_lens) > 1
    assert r["total_scored_tokens"] == n_tok - 1  # every token after BOS scored exactly once

    model2 = _TinyLM(len(tok), ctx=4096)
    r2 = H.score_bpb(model2, tok, docs, device=dev, max_seq_len=64, exact_window=True)
    assert max(model2.input_lens) == 64 == r2["max_input_len_used"] and r2["exact_window"]
    assert r2["total_scored_tokens"] == n_tok - 1

    model3 = _TinyLM(len(tok), ctx=32)  # model context smaller than requested: clamp is reported, strict raises
    r3 = H.score_bpb(model3, tok, docs, device=dev, max_seq_len=64)
    assert r3["max_seq_len"] == 32 and r3["window_clamped"] and r3["requested_max_seq_len"] == 64
    with pytest.raises(ValueError):
        H.score_bpb(_TinyLM(len(tok), ctx=32), tok, docs, device=dev, max_seq_len=64, strict_window=True)


@needs_tok
def test_score_bpb_subsets(tmp_path):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(str(TOKENIZER_DIR))
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(json.dumps({"text": "def a(x):\n    return x * 2\n"}) + "\n", encoding="utf-8")
    b.write_text(
        json.dumps({"text": "def b(x):\n    return x * 3\n"}) + "\n" + json.dumps({"text": "class C:\n    pass\n"}) + "\n",
        encoding="utf-8",
    )
    model = _TinyLM(len(tok), ctx=128)
    out = H.score_bpb_subsets({"clean": a, "overlap": b}, model, tok, device=torch.device("cpu"), max_seq_len=32)
    assert set(out) == {"clean", "overlap"}
    assert out["clean"]["docs_scored"] == 1 and out["overlap"]["docs_scored"] == 2
    whole = H.score_bpb(_TinyLM(len(tok), ctx=128), tok, a, device=torch.device("cpu"), max_seq_len=32)
    assert out["clean"]["bpb"] == whole["bpb"] and out["clean"]["total_scored_tokens"] == whole["total_scored_tokens"] > 0
    assert out["overlap"]["total_scored_tokens"] > out["clean"]["total_scored_tokens"]
