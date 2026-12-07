"""CPU tests for the likelihood / bpb code eval (plan C5-L1): fixture tokenizer, stand-in models, no GPU."""
from __future__ import annotations

import json
import math
import random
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

import likelihood_code_eval as LC  # noqa: E402
from orrery import formats  # noqa: E402
from orrery.bpb import bpb, build_byte_length_table  # noqa: E402


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    from orrery import code_tokenizer

    corpus = ["echo returned value; returned=1\nfunction Get-Thing { param($x) return $x }\n"
              "for f in *.sh; do echo \"$f\"; done\n"] * 60 + ["caf\u00e9 \u4e16\u754c\r\n"] * 10
    return code_tokenizer.train_code_tokenizer(tmp_path_factory.mktemp("tok"), corpus, vocab_size=600)


@pytest.fixture(scope="module")
def doc_start(tok):
    return (tok.get_vocab()[formats.FILE_SEP], "file_sep")


class Memoriser(torch.nn.Module):
    """Has 'memorised' exactly the given token sequences: predicts the next token of a known sequence with
    certainty as long as the prefix seen so far matches it; uniform after the first divergence."""

    def __init__(self, vocab, known):
        super().__init__()
        self.vocab = vocab
        self.known = [tuple(k) for k in known]

    def forward(self, input_ids, use_cache=False):
        logits = torch.zeros(*input_ids.shape, self.vocab)
        for row in range(input_ids.shape[0]):
            seq = input_ids[row].tolist()
            best, best_n = None, 1
            for known in self.known:  # the memorised sequence that shares the longest prefix with the input
                n = 0
                while n < min(len(seq), len(known)) and seq[n] == known[n]:
                    n += 1
                if n > best_n:
                    best, best_n = known, n
            if best is not None:
                for pos in range(min(best_n, len(best) - 1)):
                    logits[row, pos, best[pos + 1]] = 25.0
        return SimpleNamespace(logits=logits)


class Uniform(torch.nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab

    def forward(self, input_ids, use_cache=False):
        return SimpleNamespace(logits=torch.zeros(*input_ids.shape, self.vocab))


def _items(n=6):
    rows = LC.load_gold_items("bash_suite", limit=n)
    return rows


def test_suite_gold_sets_load_with_expected_sizes_and_fields():
    for name, ext in (("bash_suite", ".sh"), ("powershell_suite", ".ps1")):
        items = LC.load_gold_items(name)
        assert len(items) == 100 and all(it.gold.strip() and it.context.strip() and it.path.endswith(ext) for it in items)
        assert len({it.name for it in items}) == 100
    with pytest.raises(ValueError, match="unknown gold set"):
        LC.load_gold_items("nope")
    with pytest.raises(ValueError, match="explicit path"):
        LC.load_gold_items("mbpp_sanitized_test")


def test_mbpp_rows_load_from_a_local_cache_with_the_harness_header(tmp_path):
    rows = [{"task_id": 11, "prompt": "Write a function to add two numbers.", "code": "def add(a, b):\n    return a + b\n",
             "test_list": ["assert add(1, 2) == 3"], "test_imports": ["import math"]}]
    path = tmp_path / "mbpp.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (item,) = LC.load_gold_items("mbpp_sanitized_test", path=path)
    assert item.gold == rows[0]["code"] and item.name == "mbpp-sanitized-11" and item.path.endswith(".py")
    assert item.context.startswith("import math\n\n# Task: Write a function to add two numbers.")


def test_only_gold_tokens_are_scored_and_bytes_are_exact(tok, doc_start):
    item = LC.GoldItem("bash_suite", "t", "t.sh", "#!/bin/bash\n# print it\nshow() {\n", "    echo \"caf\u00e9 \u4e16\u754c\"\r\n")
    enc = LC.encode_gold_item(tok, item, doc_start)
    assert enc.ids[0] == doc_start[0] and enc.boundary_excluded == 0
    table = build_byte_length_table(tok)
    scored_text = tok.decode([enc.ids[p] for p in enc.scored])
    assert scored_text == item.gold
    assert int(sum(int(table[enc.ids[p]]) for p in enc.scored)) == len(item.gold.encode("utf-8"))
    # the context before the first scored position decodes to the header + context
    assert tok.decode(list(enc.ids[1: enc.scored[0]])) == "t.sh\n" + item.context


def test_boundary_straddling_token_is_excluded_with_its_bytes(tok, doc_start):
    # " returned" is one BPE token in this vocabulary, so splitting inside it makes a token straddle the boundary
    assert len(tok.encode(" returned", add_special_tokens=False)) == 1
    item = LC.GoldItem("bash_suite", "t", "t.sh", "echo returne", "d value\n")
    enc = LC.encode_gold_item(tok, item, doc_start)
    assert enc.boundary_excluded == 1
    table = build_byte_length_table(tok)
    scored_bytes = int(sum(int(table[enc.ids[p]]) for p in enc.scored))
    straddle = tok.encode(" returned", add_special_tokens=False)[0]
    assert straddle not in [enc.ids[p] for p in enc.scored]
    assert scored_bytes == len(item.gold.encode("utf-8")) - len("d".encode("utf-8"))  # the 'd' lives inside the excluded token
    # the metric uses exactly those bytes
    res = LC.score_gold_items(Uniform(len(tok)), tok, [item], device="cpu", doc_start=doc_start, window=128)
    s = res["sets"]["bash_suite"]
    assert s["gold_bytes"] == scored_bytes and s["boundary_excluded"] == 1
    assert s["bpb"] == pytest.approx(bpb(s["gold_tokens"] * math.log(len(tok)), scored_bytes))


def test_uniform_model_bpb_matches_the_closed_form_and_aggregates_by_set(tok, doc_start):
    items = _items(5) + LC.load_gold_items("powershell_suite", limit=4)
    res = LC.score_gold_items(Uniform(len(tok)), tok, items, device="cpu", doc_start=doc_start, window=2048, batch_size=3)
    assert set(res["sets"]) == {"bash_suite", "powershell_suite"} and res["schema"] == LC.SCHEMA
    for s in res["sets"].values():
        assert s["mean_nll_per_token"] == pytest.approx(math.log(len(tok)), abs=1e-5)
        assert s["bpb"] == pytest.approx(s["gold_tokens"] * math.log(len(tok)) / (s["gold_bytes"] * math.log(2.0)), rel=1e-6)
        assert len(s["per_item_bpb"]) == s["n_items"]
    assert res["macro_bpb"] == pytest.approx(sum(s["bpb"] for s in res["sets"].values()) / 2)


def test_memorised_gold_scores_lower_than_shuffled_gold(tok, doc_start):
    items = _items(6)
    known = [LC.encode_gold_item(tok, it, doc_start).ids for it in items]
    model = Memoriser(len(tok), known)
    rng = random.Random(0)
    shuffled = []
    for it in items:
        words = it.gold.split(" ")
        rng.shuffle(words)
        shuffled.append(LC.GoldItem(it.set_name, it.name, it.path, it.context, " ".join(words)))
    real = LC.score_gold_items(model, tok, items, device="cpu", doc_start=doc_start, window=2048)["sets"]["bash_suite"]
    shuf = LC.score_gold_items(model, tok, shuffled, device="cpu", doc_start=doc_start, window=2048)["sets"]["bash_suite"]
    assert real["bpb"] < 0.01 and real["bpb"] < shuf["bpb"]
    assert shuf["bpb"] > real["bpb"] + 0.5


def test_context_tokens_do_not_enter_the_score(tok, doc_start):
    """A model that is perfect on the context but uniform on the gold must score the uniform bpb."""
    item = _items(1)[0]
    enc = LC.encode_gold_item(tok, item, doc_start)

    class ContextOnly(torch.nn.Module):
        def forward(self, input_ids, use_cache=False):
            logits = torch.zeros(*input_ids.shape, len(tok))
            for pos in range(enc.scored[0] - 1):
                logits[0, pos, enc.ids[pos + 1]] = 40.0
            return SimpleNamespace(logits=logits)

    res = LC.score_gold_items(ContextOnly(), tok, [item], device="cpu", doc_start=doc_start, window=2048)
    assert res["sets"]["bash_suite"]["mean_nll_per_token"] == pytest.approx(math.log(len(tok)), abs=1e-5)


def test_over_window_item_raises_and_empty_inputs_are_refused(tok, doc_start):
    item = _items(1)[0]
    with pytest.raises(ValueError, match="over the window"):
        LC.score_gold_items(Uniform(len(tok)), tok, [item], device="cpu", doc_start=doc_start, window=8)
    with pytest.raises(ValueError, match="at least one item"):
        LC.score_gold_items(Uniform(len(tok)), tok, [], device="cpu", doc_start=doc_start, window=100)


def test_decontamination_coverage_reports_unblocked_gold():
    items = _items(4)

    class Filter:
        def __init__(self, blocked):
            self.blocked = blocked

        def check_document(self, text):
            return "blocked_15gram_overlap" if any(g in text for g in self.blocked) else None

    covered = LC.decontamination_coverage(items, Filter([it.gold for it in items]))["bash_suite"]
    assert covered["covered"] and covered["blocked"] == 4 and covered["reasons"] == {"blocked_15gram_overlap": 4}
    partial = LC.decontamination_coverage(items, Filter([items[0].gold]))["bash_suite"]
    assert not partial["covered"] and partial["blocked"] == 1 and partial["unblocked"] == [it.name for it in items[1:]]
    assert partial["blocked_fraction"] == 0.25


def test_cli_arguments_parse():
    args = LC._parse_args(["--model", "m", "--sets", "bash_suite", "--window", "512", "--decontamination-check"])
    assert args.sets == ["bash_suite"] and args.window == 512 and args.decontamination_check
    with pytest.raises(SystemExit):
        LC._parse_args(["--model", "m", "--sets", "nope"])


def test_decontamination_verdict_flags_uncovered_sets():
    cov = {"a": {"covered": True}, "b": {"covered": False}}
    v = LC.decontamination_verdict(cov)
    assert v["uncovered_sets"] == ["b"] and v["numbers_usable"] is False and v["sets"] is cov
    assert LC.decontamination_verdict({"a": {"covered": True}})["numbers_usable"] is True
    assert LC.decontamination_verdict({})["numbers_usable"] is False


def test_decontamination_check_is_on_by_default_and_model_optional_only_for_check_only():
    assert LC._parse_args(["--model", "m"]).decontamination_check is True
    assert LC._parse_args(["--model", "m", "--no-decontamination-check"]).decontamination_check is False
    only = LC._parse_args(["--decontamination-only"])
    assert only.model is None and only.decontamination_only
    with pytest.raises(SystemExit):
        LC._parse_args([])
    with pytest.raises(SystemExit):
        LC._parse_args(["--decontamination-only", "--no-decontamination-check"])


def test_decontamination_only_runs_without_a_model(monkeypatch, tmp_path, capsys):
    import types

    class Filter:
        def check_document(self, text):
            return None

    monkeypatch.setitem(sys.modules, "orrery.wasi_factory", types.SimpleNamespace(OrreryZeroDecontaminator=Filter))
    out = tmp_path / "d.json"
    res = LC.main(["--decontamination-only", "--sets", "bash_suite", "--limit", "3", "--out", str(out)])
    assert res["decontamination"]["numbers_usable"] is False and res["decontamination"]["uncovered_sets"] == ["bash_suite"]
    assert json.loads(out.read_text(encoding="utf-8"))["decontamination"]["sets"]["bash_suite"]["n_items"] == 3
