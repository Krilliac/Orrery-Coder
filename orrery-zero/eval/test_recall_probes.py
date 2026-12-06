"""CPU tests for the synthetic recall probes (fixture tokenizer, oracle / uniform stand-in models, no GPU)."""
from __future__ import annotations

import math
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

import recall_probes as RP  # noqa: E402

WINDOW = 2048


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    from orrery import code_tokenizer

    corpus = [f'T["k{i}"] = "{1000 + i}"\n  "a{i}": "amber basalt",\nThe code for k{i} is "{2000 + i}".\n' for i in range(120)]
    return code_tokenizer.train_code_tokenizer(tmp_path_factory.mktemp("tok"), corpus, vocab_size=512)


@pytest.fixture(scope="module")
def items(tok):
    from orrery import formats

    return RP.generate_probe_set(tok, seed=7, items_per_cell=2, window=WINDOW, doc_start_id=tok.get_vocab()[formats.FILE_SEP])


class Uniform(torch.nn.Module):
    """Zero logits: every position predicts the uniform distribution over ``vocab``."""

    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab

    def forward(self, input_ids, use_cache=False):
        return SimpleNamespace(logits=torch.zeros(*input_ids.shape, self.vocab))


class Oracle(torch.nn.Module):
    """Predicts the next token of any known sequence with certainty; ``with_nocontext=False`` leaves the
    no-context prompts uniform (the model 'recalls' only when the definitions are present)."""

    def __init__(self, vocab, items, with_nocontext):
        super().__init__()
        self.vocab = vocab
        self.known = [it.ids for it in items] + ([it.nocontext_ids for it in items] if with_nocontext else [])

    def forward(self, input_ids, use_cache=False):
        logits = torch.zeros(*input_ids.shape, self.vocab)
        for row in range(input_ids.shape[0]):
            seq = tuple(input_ids[row].tolist())
            for known in self.known:
                if seq[: len(known)] == known:
                    for pos in range(len(known) - 1):
                        logits[row, pos, known[pos + 1]] = 30.0
                    break
        return SimpleNamespace(logits=logits)


def test_same_seed_same_hash_and_different_seed_differs(tok):
    kw = dict(items_per_cell=1, window=WINDOW)
    a = RP.generate_probe_set(tok, seed=3, **kw)
    b = RP.generate_probe_set(tok, seed=3, **kw)
    c = RP.generate_probe_set(tok, seed=4, **kw)
    assert RP.probe_set_hash(a) == RP.probe_set_hash(b) and a == b
    assert RP.probe_set_hash(a) != RP.probe_set_hash(c)


def test_grid_values_and_value_span_decode(tok, items):
    assert len(items) == 3 * 3 * 3 * 2
    assert {it.n_pairs for it in items} == {4, 16, 64} and {it.fill for it in items} == {"0", "512", "fill"}
    seen_number = seen_words = False
    for it in items:
        assert tok.decode(list(it.ids[it.value_start: it.value_end])) == it.value
        assert tok.decode(list(it.nocontext_ids[it.nocontext_value_start: it.nocontext_value_end])) == it.value
        seen_number |= it.value.isdigit() and len(it.value) == 4
        seen_words |= len(it.value.split()) == 2
        # the key is defined with its value in the context prompt (N definitions) ...
        text = tok.decode(list(it.ids))
        assert text.count(it.key) == 2 and text.count(it.value) >= 2  # definition + the scored answer
    assert seen_number and seen_words


def test_nocontext_prompt_has_no_definition_of_the_key(tok, items):
    for it in items:
        prefix = tok.decode(list(it.nocontext_ids[: it.nocontext_value_start]))
        assert prefix.count(it.key) == 1, "only the query mentions the key"
        assert it.value not in prefix
        assert len(it.nocontext_ids) < len(it.ids)


def test_document_header_and_value_alternation(tok, items):
    from orrery import formats

    sep = tok.get_vocab()[formats.FILE_SEP]
    assert all(it.ids[0] == sep and it.nocontext_ids[0] == sep for it in items)


def test_fill_cell_reaches_the_window_and_zero_cell_does_not(items):
    for it in items:
        if it.fill == "fill":
            assert WINDOW - 32 <= len(it.ids) <= WINDOW - RP.DEFAULT_MARGIN
        assert len(it.ids) <= WINDOW
        if it.fill == "512":
            assert it.filler_tokens == 512
        if it.fill == "0":
            assert it.filler_tokens == 0 and len(it.ids) < WINDOW - 400


def test_over_window_item_raises_at_generation_and_scoring(tok, items):
    with pytest.raises(ValueError, match="fails closed"):
        RP.generate_probe_set(tok, n_values=(64,), fills=(0,), items_per_cell=1, window=300)
    with pytest.raises(ValueError, match="fails closed"):
        RP.generate_probe_set(tok, n_values=(4,), fills=(512,), items_per_cell=1, window=400)
    with pytest.raises(ValueError, match="over the window"):
        RP.score_recall_probes(Uniform(len(tok)), items[:1], device="cpu", window=len(items[0].ids) - 1, bootstrap=0)


@pytest.mark.parametrize("bad", [dict(kinds=("nope",)), dict(n_values=(1,)), dict(fills=(-1,)), dict(fills=("x",)),
                                 dict(items_per_cell=0), dict(kinds=())])
def test_bad_grid_is_refused(tok, bad):
    with pytest.raises(ValueError):
        RP.generate_probe_set(tok, **bad)


def test_uniform_model_scores_chance_with_value_nll_ln_v(tok, items):
    sub = RP.subset_per_cell(items, 1)
    res = RP.score_recall_probes(Uniform(len(tok)), sub, device="cpu", window=WINDOW, bootstrap=50)
    assert res["macro"]["acc"] == 0.0
    assert abs(res["macro"]["value_nll"] - math.log(len(tok))) < 1e-4
    assert abs(res["macro"]["nocontext_nll"] - math.log(len(tok))) < 1e-4
    assert abs(res["macro"]["recall_gain"]) < 1e-4
    assert res["probe_set_hash"] == RP.probe_set_hash(sub) and res["n_items"] == len(sub)


def test_oracle_scores_perfect_and_recall_gain_is_positive_when_only_context_helps(tok, items):
    sub = RP.subset_per_cell(items, 1)
    both = RP.score_recall_probes(Oracle(len(tok), sub, True), sub, device="cpu", window=WINDOW, bootstrap=0)
    assert both["macro"]["acc"] == 1.0 and both["macro"]["value_nll"] < 1e-6
    assert abs(both["macro"]["recall_gain"]) < 1e-6  # a model that knows the no-context answer too gains nothing
    ctx_only = RP.score_recall_probes(Oracle(len(tok), sub, False), sub, device="cpu", window=WINDOW, bootstrap=200)
    assert ctx_only["macro"]["acc"] == 1.0
    assert ctx_only["macro"]["recall_gain"] == pytest.approx(math.log(len(tok)), abs=1e-3)
    lo, hi = ctx_only["macro"]["recall_gain_ci95"]
    assert lo <= ctx_only["macro"]["recall_gain"] + 1e-9 and hi >= ctx_only["macro"]["recall_gain"] - 1e-9
    assert set(ctx_only["per_kind"]) == {"mqar_py", "kv_json", "kv_en"} and len(ctx_only["cells"]) == 27


def test_batching_and_padding_do_not_change_scores(tok, items):
    sub = RP.subset_per_cell(items, 1)[:9]
    a = RP.score_recall_probes(Oracle(len(tok), sub, False), sub, device="cpu", batch_size=1, bootstrap=0)
    b = RP.score_recall_probes(Oracle(len(tok), sub, False), sub, device="cpu", batch_size=5, bootstrap=0)
    assert a["macro"] == b["macro"] and a["cells"] == b["cells"]


def test_subset_per_cell_keeps_every_cell_and_order(items):
    sub = RP.subset_per_cell(items, 1)
    assert len(sub) == 27 and [it.cell for it in sub] == sorted({it.cell for it in items}, key=[it.cell for it in items].index)
    assert all(it.index == 0 for it in sub)
    with pytest.raises(ValueError):
        RP.subset_per_cell(items, 0)
    with pytest.raises(ValueError):
        RP.score_recall_probes(Uniform(8), [], device="cpu")


@pytest.mark.parametrize("name", ["tok32k_ml_v2", "tok32k_code_v2"])
def test_default_grid_fits_the_2048_window_with_the_real_tokenizers(name):
    from orrery.artifact_paths import resolve_work_root

    path = resolve_work_root(REPO_ROOT) / "orrery-zero" / "tokenizer" / name
    if not (path / "tokenizer.json").is_file():
        pytest.skip(f"{name} not available")
    from transformers import PreTrainedTokenizerFast

    real = PreTrainedTokenizerFast.from_pretrained(str(path), local_files_only=True)
    sep = real.get_vocab().get("<|file_sep|>")
    items = RP.generate_probe_set(real, items_per_cell=2, window=2048, doc_start_id=sep)
    assert len(items) == 54 and max(len(it.ids) for it in items) == 2048 - RP.DEFAULT_MARGIN
    assert all(real.decode(list(it.ids[it.value_start: it.value_end])) == it.value for it in items)
