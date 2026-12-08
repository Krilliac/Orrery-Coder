"""Tests for the E1 harness: prompt stripping/reassembly, statistics, and bpb windowing."""
from __future__ import annotations

import ast
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_e1_harness as H  # noqa: E402

WORK_ROOT = H.WORK_ROOT
TOKENIZER_DIR = WORK_ROOT / "orrery-zero" / "tokenizer" / "tok32k_code_v2"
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


@pytest.mark.parametrize("path", ["", "src/main.py"])
@pytest.mark.parametrize("sep_id", [15, None], ids=["special", "literal"])
def test_score_bpb_uses_manifest_file_document_opener(tmp_path, path, sep_id):
    from orrery import code_tokenizer, formats
    from orrery.tests.tokenizer_fixture import shard_prompt_tokens

    tok = code_tokenizer.train_code_tokenizer(tmp_path / "tok", ["x = 3\n"], vocab_size=400)
    docs = tmp_path / "docs.jsonl"
    text = "x = '日'\n<eos>"
    docs.write_text(json.dumps({"text": text, "path": path}) + "\n", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "document_format": "<|file_sep|>{path}\n{code}<eos>", "file_sep_token_id": sep_id,
    }), encoding="utf-8")
    seen = []
    model = _TinyLM(len(tok), ctx=128)
    model.register_forward_pre_hook(lambda _m, _a, kw: seen.append(kw["input_ids"].tolist()[0]), with_kwargs=True)
    result = H.score_bpb(model, tok, docs, device=torch.device("cpu"), max_seq_len=128)
    expected = shard_prompt_tokens(tok, path, text, sep_id)
    document = formats.build_file_document(path, text)
    opener = formats.FILE_SEP if sep_id is not None else tok.decode(expected[:1], skip_special_tokens=False)
    assert seen == [expected[:-1]]
    assert result["total_utf8_bytes"] == len(document.encode("utf-8")) - len(opener.encode("utf-8"))
    assert result["total_scored_tokens"] == len(expected) - 1
    assert result["bos_prepended"] is False

    # Explicit manifests work when the held-out file is copied away from its shards.
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    (tmp_path / "manifest.json").unlink()
    explicit = H.score_bpb(model, tok, docs, device=torch.device("cpu"), manifest=manifest)
    assert explicit["bpb"] == result["bpb"]
    assert H.parse_args(["--data-manifest", "training.json"]).data_manifest == Path("training.json")


@pytest.mark.parametrize("from_manifest", [False, True], ids=["checkpoint", "explicit-manifest"])
def test_evaluate_model_encodes_greedy_and_sampled_code_prompts(tmp_path, monkeypatch, from_manifest):
    from orrery import code_tokenizer, formats, wasi_factory
    from orrery.tests.tokenizer_fixture import shard_prompt_tokens

    tok = code_tokenizer.train_code_tokenizer(tmp_path / "tok", ["def f():\n    pass\n"], vocab_size=400)
    sep = tok.get_vocab()[formats.FILE_SEP]
    he = dict(_task("def f():\n    # <eos>\n", "f"), id="HumanEval/0", tests=[], imports=[])
    mb = dict(he, id="mbpp-sanitized-7", benchmark="mbpp_sanitized")
    seen = []

    def generate(input_ids, num_return_sequences=1, **kwargs):
        seen.append(input_ids[0].tolist())
        return input_ids.repeat(num_return_sequences, 1)

    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=128), generate=generate)
    meta = {"source_kind": "orrery_state_pt"}
    manifest = None
    if from_manifest:
        manifest = tmp_path / "training.json"
        manifest.write_text(json.dumps({"document_format": formats.FILE_SEP, "file_sep_token_id": sep}), encoding="utf-8")
    else:
        meta["document_start"] = {"id": sep, "kind": "file_sep"}

    class Pool:
        def __init__(self, *args, **kwargs):
            pass

        def check_batch(self, candidates):
            assert all(not src.startswith(formats.FILE_SEP) for src, *_ in candidates)
            return [{"passed": False} for _ in candidates]

        def provenance(self):
            return {}

        def close(self):
            pass

    monkeypatch.setattr(wasi_factory, "WasiJudgePool", Pool)
    monkeypatch.setattr(H, "load_eval_model_and_tokenizer", lambda *a, **kw: (model, tok, meta))
    monkeypatch.setattr(H, "load_humaneval_tasks", lambda *a: [he])
    monkeypatch.setattr(H, "load_mbpp_sanitized_tasks", lambda *a, **kw: [mb])
    H.evaluate_model("stub", heldout_bpb_path=None, data_manifest=manifest, device_spec="cpu",
                     skip_bpb=True, n_samples=2, gen_batch_size=2, strip_prompt_tail=True)
    he_ids = shard_prompt_tokens(tok, "HumanEval_0.py", he["prompt"].rstrip(), sep)
    mb_ids = shard_prompt_tokens(tok, "mbpp-sanitized-7.py", mb["prompt"].rstrip(), sep)
    assert seen == [he_ids, he_ids, mb_ids, mb_ids]


def test_score_bpb_legacy_bos_tokenizer_still_opens_with_bos(tmp_path):
    from orrery import code_tokenizer

    tok = code_tokenizer.train_code_tokenizer(tmp_path / "tok", ["x = 3\n"], vocab_size=400)
    text = "x = 3\n"
    docs = tmp_path / "docs.jsonl"
    docs.write_text(json.dumps({"text": text, "path": "ignored-by-legacy.py"}) + "\n", encoding="utf-8")
    seen = []
    model = _TinyLM(len(tok), ctx=128)
    model.register_forward_pre_hook(lambda _m, _a, kw: seen.append(kw["input_ids"].tolist()[0]), with_kwargs=True)
    result = H.score_bpb(model, tok, docs, device=torch.device("cpu"))
    expected = [tok.bos_token_id] + tok.encode(text, add_special_tokens=False)
    assert seen == [expected[:-1]]
    assert result["bos_prepended"] is True
    assert result["total_utf8_bytes"] == len(text.encode("utf-8"))


def test_orrery_dir_tokenizer_never_enables_remote_code(tmp_path, monkeypatch):
    """A checkpoint config.json with model_type=orrery must not switch trust_remote_code on."""
    import transformers
    from orrery.modeling_orrery import OrreryForCausalLM

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"model_type": "orrery"}), encoding="utf-8")

    class _Tok:
        pad_token_id = 0

        def __len__(self):
            return 3

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace()

    auto_calls, fast_calls = [], []
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        staticmethod(lambda *a, **kw: auto_calls.append(kw) or _Tok()))
    monkeypatch.setattr(transformers.PreTrainedTokenizerFast, "from_pretrained",
                        staticmethod(lambda *a, **kw: fast_calls.append(kw) or _Tok()))
    monkeypatch.setattr(OrreryForCausalLM, "from_pretrained", staticmethod(lambda *a, **kw: _Model()))
    monkeypatch.setattr(H, "restore_release_document_start", lambda *a, **kw: None)

    H.load_eval_model_and_tokenizer(str(ckpt), device=torch.device("cpu"), dtype=torch.float32,
                                    local_files_only=True)
    assert len(fast_calls) == 1 and auto_calls == []
    assert "trust_remote_code" not in fast_calls[0] or fast_calls[0]["trust_remote_code"] is False

    # The explicit flag remains a legitimate opt-in.
    H.load_eval_model_and_tokenizer(str(ckpt), device=torch.device("cpu"), dtype=torch.float32,
                                    local_files_only=True, trust_remote_code=True)
    assert auto_calls[0]["trust_remote_code"] is True


# --- E1 receipts: tokenizer_json_sha256 + v2-bos tag rule (plan C5-T0 / lane D step 1) ---

def _write_tok_json(path: Path, post_processor) -> bytes:
    path.mkdir(parents=True, exist_ok=True)
    raw = json.dumps({"version": "1.0", "post_processor": post_processor}).encode("utf-8")
    (path / "tokenizer.json").write_bytes(raw)
    return raw


def test_tokenizer_provenance_sha_and_tag_rule(tmp_path):
    import hashlib

    bos = {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<bos>", "type_id": 0}},
                                                      {"Sequence": {"id": "A", "type_id": 0}}]}
    raw_bos = _write_tok_json(tmp_path / "old", bos)
    raw_null = _write_tok_json(tmp_path / "new", None)
    old = H.tokenizer_provenance(None, tokenizer_dir=tmp_path / "old", model_spec="x")
    new = H.tokenizer_provenance(None, tokenizer_dir=tmp_path / "new", model_spec="x")
    assert old == {"tokenizer_json_sha256": hashlib.sha256(raw_bos).hexdigest(), "tag": "v2-bos", "sha_source": "file"}
    assert new["tokenizer_json_sha256"] == hashlib.sha256(raw_null).hexdigest()
    assert new["tag"] == "no-auto-bos"
    assert old["tokenizer_json_sha256"] != new["tokenizer_json_sha256"]
    # A local model dir supplies the file when --tokenizer-dir is absent.
    assert H.tokenizer_provenance(None, tokenizer_dir=None, model_spec=str(tmp_path / "old")) == old
    # ByteLevel-only is not an automatic BOS; an unknown processor never aliases either tag.
    _write_tok_json(tmp_path / "bl", {"type": "ByteLevel"})
    assert H.tokenizer_provenance(None, tokenizer_dir=tmp_path / "bl", model_spec="x")["tag"] == "no-auto-bos"
    _write_tok_json(tmp_path / "odd", {"type": "Mystery"})
    assert H.tokenizer_provenance(None, tokenizer_dir=tmp_path / "odd", model_spec="x")["tag"] == "other-post-processor"


def test_tokenizer_provenance_falls_back_to_serialized_tokenizer(tmp_path):
    from orrery import code_tokenizer

    tok = code_tokenizer.train_code_tokenizer(tmp_path / "tok", ["x = 3\n"], vocab_size=400)
    info = H.tokenizer_provenance(tok, tokenizer_dir=None, model_spec="not-a-local-dir")
    assert info["sha_source"] == "serialized" and len(info["tokenizer_json_sha256"]) == 64
    assert H.tokenizer_provenance(object(), tokenizer_dir=None, model_spec="nope")["tag"] is None


def test_e1_entries_with_different_tokenizer_tags_never_compare():
    orrery_meta = {"source_kind": "orrery_state_pt"}
    legacy = {"meta": orrery_meta}  # v2-era receipt: no tokenizer field
    tagged_old = {"meta": orrery_meta, "tokenizer": {"tag": "v2-bos"}}
    tagged_new = {"meta": orrery_meta, "tokenizer": {"tag": "no-auto-bos"}}
    assert H.receipt_tokenizer_tag(legacy) == "v2-bos"
    assert H.e1_entries_comparable(legacy, tagged_old) == (True, "ok")
    ok, why = H.e1_entries_comparable(legacy, tagged_new)
    assert not ok and "v2-bos" in why and "no-auto-bos" in why
    assert H.receipt_tokenizer_tag({"meta": {"source_kind": "hf_hub"}}) == "untagged"


def test_evaluate_model_records_tokenizer_provenance(tmp_path, monkeypatch):
    from orrery import wasi_factory

    _write_tok_json(tmp_path / "tokd", None)

    class Pool:
        def __init__(self, *a, **k):
            pass

        def provenance(self):
            return {}

        def close(self):
            pass

    monkeypatch.setattr(wasi_factory, "WasiJudgePool", Pool)
    monkeypatch.setattr(H, "load_eval_model_and_tokenizer",
                        lambda *a, **kw: (SimpleNamespace(config=SimpleNamespace()), object(), {"source_kind": "hf_hub"}))
    monkeypatch.setattr(H, "load_humaneval_tasks", lambda *a: [])
    monkeypatch.setattr(H, "load_mbpp_sanitized_tasks", lambda *a, **kw: [])
    monkeypatch.setattr(H, "evaluate_code_benchmark", lambda *a, **kw: {})
    entry = H.evaluate_model("stub", tokenizer_dir=tmp_path / "tokd", heldout_bpb_path=None,
                             device_spec="cpu", skip_bpb=True)
    assert entry["tokenizer"]["tag"] == "no-auto-bos"
    assert len(entry["tokenizer"]["tokenizer_json_sha256"]) == 64


# --- E1 --recall-probes (plan C3-1) ---

def test_recall_probes_cli_flags_parse():
    args = H.parse_args(["--recall-probes", "--recall-window", "1024", "--recall-seed", "5"])
    assert args.recall_probes and args.recall_window == 1024 and args.recall_seed == 5
    assert H.parse_args([]).recall_probes is False


def test_evaluate_model_scores_recall_probes_only_when_asked(tmp_path, monkeypatch):
    from orrery import code_tokenizer, formats, wasi_factory
    from test_recall_probes import Uniform

    corpus = [f'T["k{i}"] = "{1000 + i}"\nThe code for k{i} is "amber basalt".\n' for i in range(100)]
    tok = code_tokenizer.train_code_tokenizer(tmp_path / "tok", corpus, vocab_size=512)
    sep = tok.get_vocab()[formats.FILE_SEP]

    class Pool:
        def __init__(self, *a, **k):
            pass

        def provenance(self):
            return {}

        def close(self):
            pass

    model = Uniform(len(tok))
    model.config = SimpleNamespace(max_position_embeddings=2048)
    meta = {"source_kind": "orrery_state_pt", "document_start": {"id": sep, "kind": "file_sep"}}
    monkeypatch.setattr(wasi_factory, "WasiJudgePool", Pool)
    monkeypatch.setattr(H, "load_eval_model_and_tokenizer", lambda *a, **kw: (model, tok, meta))
    monkeypatch.setattr(H, "load_humaneval_tasks", lambda *a: [])
    monkeypatch.setattr(H, "load_mbpp_sanitized_tasks", lambda *a, **kw: [])
    monkeypatch.setattr(H, "evaluate_code_benchmark", lambda *a, **kw: {})
    off = H.evaluate_model("stub", heldout_bpb_path=None, device_spec="cpu", skip_bpb=True)
    assert "recall" not in off
    on = H.evaluate_model("stub", heldout_bpb_path=None, device_spec="cpu", skip_bpb=True, recall_probes=True)
    rec = on["recall"]
    assert rec["window"] == 2048 and rec["n_items"] == 108 and rec["macro"]["acc"] == 0.0
    assert rec["macro"]["value_nll"] == pytest.approx(math.log(len(tok)), abs=1e-4)
    with pytest.raises(ValueError, match="exceeds the model context"):
        H.evaluate_model("stub", heldout_bpb_path=None, device_spec="cpu", skip_bpb=True, recall_probes=True,
                         recall_window=4096)
