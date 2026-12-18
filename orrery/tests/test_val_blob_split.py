"""Code/blob split of the validation loss (``evaluate_val(blob_opener=...)``): the rule-B mask, the token-weighted
recombination, and that ``val_loss`` itself does not move. CPU-only, tiny model, no checkpoint."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.train_lm as train_lm  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.tests.test_audit_train import _gqa_cfg  # noqa: E402

CPU = torch.device("cpu")
VOCAB = 64
OPENER = 5  # the id every hand-built sequence uses as a "\x.." opener
FILLER = 9


def _table(*ids: int) -> torch.Tensor:
    t = torch.zeros(VOCAB, dtype=torch.bool)
    for i in ids:
        t[i] = True
    return t


def _row(length: int, opener_positions) -> torch.Tensor:
    row = torch.full((length,), FILLER, dtype=torch.long)
    for p in opener_positions:
        row[p] = OPENER
    return row


def _blob_positions(row: torch.Tensor) -> list[int]:
    return torch.nonzero(train_lm.blob_token_mask(row[None], _table(OPENER))[0]).flatten().tolist()


def _reference_mask(row: torch.Tensor, is_opener: torch.Tensor) -> list[bool]:
    """Rule B written out token by token: opener in [i-7, i] and >= 8 openers in [i-31, i+32] (clipped to the row)."""
    o = [bool(is_opener[int(t)]) for t in row]
    n = len(o)
    return [
        any(o[max(i - 7, 0): i + 1]) and sum(o[max(i - 31, 0): min(i + 33, n)]) >= 8
        for i in range(n)
    ]


def test_mask_no_openers_is_all_code():
    assert _blob_positions(_row(100, [])) == []


def test_mask_single_opener_is_not_a_blob():
    assert _blob_positions(_row(100, [50])) == []


def test_mask_seven_openers_are_not_enough_but_eight_are():
    assert _blob_positions(_row(100, range(40, 47))) == []
    # Eight consecutive openers at 40..47: dense everywhere in 14..71, trailing-8 opener for 40..54.
    assert _blob_positions(_row(100, range(40, 48))) == list(range(40, 55))


def test_mask_eight_scattered_openers_inside_the_window():
    # Openers every 4 tokens from 20 to 48 (8 of them) all sit in every window that covers 20..48 (i in 16..51 for the
    # dense rule); trail8 needs one within the last 8 tokens (i in 20..55): blob is 20..51.
    positions = list(range(20, 52, 4))
    assert len(positions) == 8
    got = _blob_positions(_row(100, positions))
    assert got == [i for i in range(100) if _reference_mask(_row(100, positions), _table(OPENER))[i]]
    assert got == list(range(20, 52))


def test_mask_window_clips_at_the_row_start_and_end():
    start = _row(12, range(8))  # openers at 0..7 of a 12-token row
    assert _blob_positions(start) == list(range(12))
    end = _row(12, range(4, 12))  # openers at 4..11
    assert _blob_positions(end) == list(range(4, 12))


def test_mask_never_reads_across_rows():
    full = _row(40, range(32, 40))  # 8 openers at the end of row 0
    empty = _row(40, [])
    mask = train_lm.blob_token_mask(torch.stack([full, empty]), _table(OPENER))
    assert mask[0].nonzero().flatten().tolist() == list(range(32, 40))
    assert not mask[1].any()
    # And the same row alone gives the same answer: rows are independent.
    assert torch.equal(mask[0], train_lm.blob_token_mask(full[None], _table(OPENER))[0])


def test_mask_matches_the_token_by_token_reference_on_random_rows():
    g = torch.Generator().manual_seed(11)
    is_opener = _table(3, 4, 5, 6)
    # 70 tokens, openers drawn with 30 % probability so sparse and dense stretches both occur.
    x = torch.where(torch.rand(6, 70, generator=g) < 0.3, torch.randint(3, 7, (6, 70), generator=g), torch.full((6, 70), 20))
    mask = train_lm.blob_token_mask(x, is_opener)
    for r in range(x.shape[0]):
        assert mask[r].tolist() == _reference_mask(x[r], is_opener)
    assert mask.any() and not mask.all()


class _FakeTokenizer:
    """decode([i]) is the ``\\x`` escape for ids 3..6 and a plain letter otherwise."""

    def __len__(self) -> int:
        return 10

    def get_vocab(self) -> dict[str, int]:
        return {f"t{i}": i for i in range(10)}

    def decode(self, ids: list[int]) -> str:
        return "\\x41" if 3 <= ids[0] <= 6 else "ab"


def test_opener_table_marks_exactly_the_hex_escape_tokens_and_pads_to_the_model_vocab():
    table, reason = train_lm.build_blob_opener_table_with_reason(_FakeTokenizer(), 16)
    assert reason is None and table.dtype == torch.bool and table.numel() == 16
    assert table.nonzero().flatten().tolist() == [3, 4, 5, 6]


def test_opener_table_never_raises():
    class Broken:
        def __len__(self) -> int:
            raise RuntimeError("boom")

    table, reason = train_lm.build_blob_opener_table_with_reason(Broken())
    assert table is None and "RuntimeError" in reason


def _model(**kw) -> train_lm.OrreryForCausalLM:
    torch.manual_seed(0)
    return train_lm.OrreryForCausalLM(OrreryConfig(**_gqa_cfg(vocab_size=VOCAB, **kw))).eval()


def _batches() -> list[torch.Tensor]:
    """Two batches (the last one smaller): row 0 is a dense blob stretch inside code, rows 1-2 are plain code."""
    g = torch.Generator().manual_seed(3)
    a = torch.randint(10, VOCAB, (3, 60), generator=g)
    a[0, 20:44] = OPENER
    a[0, 30] = 11
    b = torch.randint(10, VOCAB, (2, 60), generator=g)
    b[1, 5:15] = OPENER
    return [a, b]


OPENERS = _table(OPENER)


@pytest.mark.parametrize("chunked", [False, True])
def test_code_and_blob_losses_recombine_to_the_per_token_mean(chunked):
    model = _model(use_chunked_ce=chunked)
    batches = _batches()
    res = train_lm.evaluate_val(model, batches, CPU, with_raw=True, blob_opener=OPENERS)
    # Independent reference: per-token NLL straight from the logits, split with the mask.
    nll, blob = [], []
    with torch.no_grad():
        for x in batches:
            lg = model(input_ids=x, return_logits=True).logits[:, :-1].float()
            nll.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="none"))
            blob.append(train_lm.blob_token_mask(x, OPENERS)[:, 1:].reshape(-1))
    nll, blob = torch.cat(nll), torch.cat(blob)
    assert 0 < int(blob.sum()) < blob.numel()
    assert res["val_tokens_blob"] == int(blob.sum()) and res["val_tokens_code"] == int((~blob).sum())
    assert res["val_tokens_code"] + res["val_tokens_blob"] == res["val_tokens"]
    assert res["val_blob_frac"] == pytest.approx(float(blob.float().mean()), abs=1e-4)
    assert res["val_loss_blob"] == pytest.approx(float(nll[blob].mean()), abs=2e-4)
    assert res["val_loss_code"] == pytest.approx(float(nll[~blob].mean()), abs=2e-4)
    combined = (
        res["val_loss_code"] * res["val_tokens_code"] + res["val_loss_blob"] * res["val_tokens_blob"]
    ) / res["val_tokens"]
    assert combined == pytest.approx(res["val_loss"], abs=2e-4)
    assert combined == pytest.approx(float(nll.mean()), abs=2e-4)


def test_empty_subset_reports_none_not_zero():
    model = _model()
    x = torch.randint(10, VOCAB, (2, 40), generator=torch.Generator().manual_seed(1))
    res = train_lm.evaluate_val(model, [x], CPU, blob_opener=OPENERS)
    assert res["val_tokens_blob"] == 0 and res["val_loss_blob"] is None and res["val_blob_frac"] == 0.0
    assert res["val_loss_code"] == pytest.approx(res["val_loss"], abs=1e-4)


@pytest.mark.parametrize("chunked", [False, True])
def test_val_loss_is_identical_with_the_split_on_or_off(chunked):
    model = _model(use_chunked_ce=chunked)
    batches = _batches()
    off = train_lm.evaluate_val(model, batches, CPU, with_raw=True)
    on = train_lm.evaluate_val(model, batches, CPU, with_raw=True, blob_opener=OPENERS)
    assert on["_raw_val_loss"] == off["_raw_val_loss"]  # bit-identical, not approx
    for key in ("val_loss", "val_ppl", "val_tokens", "val_batches", "val_packed_doc_mask"):
        assert on[key] == off[key]
    split_keys = {"val_loss_code", "val_loss_blob", "val_tokens_code", "val_tokens_blob", "val_blob_frac"}
    assert split_keys <= on.keys() and not (split_keys & off.keys())


def test_split_runs_no_extra_forward():
    model = _model(use_chunked_ce=True)
    calls: list[dict] = []
    real = model.forward

    def spy(*a, **kw):
        calls.append(kw)
        return real(*a, **kw)

    model.forward = spy  # type: ignore[method-assign]
    train_lm.evaluate_val(model, _batches(), CPU)
    assert len(calls) == 2 and not any(c.get("return_logits") for c in calls)
    calls.clear()
    train_lm.evaluate_val(model, _batches(), CPU, blob_opener=OPENERS)
    assert len(calls) == 2 and not any(c.get("return_logits") for c in calls)  # same forward, no second pass


def test_families_pool_the_split_over_tokens():
    model = _model()
    a, b = _batches()
    groups = [("x", 1.0, [a]), ("y", 3.0, [b])]
    res = train_lm.evaluate_val_families(model, groups, CPU, blob_opener=OPENERS)
    ra = train_lm.evaluate_val(model, [a], CPU, blob_opener=OPENERS)
    rb = train_lm.evaluate_val(model, [b], CPU, blob_opener=OPENERS)
    assert res["val_tokens_blob"] == ra["val_tokens_blob"] + rb["val_tokens_blob"]
    assert res["val_tokens_code"] == ra["val_tokens_code"] + rb["val_tokens_code"]
    pooled = (
        ra["val_loss_blob"] * ra["val_tokens_blob"] + rb["val_loss_blob"] * rb["val_tokens_blob"]
    ) / res["val_tokens_blob"]
    assert res["val_loss_blob"] == pytest.approx(pooled, abs=2e-4)
    assert "val_loss_code" not in train_lm.evaluate_val_families(model, groups, CPU)


def test_cli_flag_defaults_on_and_can_be_turned_off():
    parser = train_lm.build_arg_parser()
    assert parser.parse_args([]).val_split_blob is True
    assert parser.parse_args(["--val-split-blob"]).val_split_blob is True
    assert parser.parse_args(["--no-val-split-blob"]).val_split_blob is False


def _reference_per_token(model, x):
    """fp32 per-token NLL of x[:, 1:] from the model's own normed hidden state, softcap after the fp32 upcast."""
    with torch.no_grad():
        h = model(input_ids=x, return_pure_ce=True).final_hidden
        lg = torch.nn.functional.linear(h[:, :-1], model.lm_head.weight).float()
        cap = float(model.config.logit_softcap)
        if cap > 0:
            lg = cap * torch.tanh(lg / cap)
        return torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="none")


@pytest.mark.parametrize("chunk", [1, 7, 59, 10_000])
def test_token_chunking_matches_the_single_chunk_and_a_reference(chunk):
    model = _model(use_chunked_ce=True, logit_softcap=30.0)
    x = _batches()[0]  # 3 rows x 60: a chunk of 59 is exactly one row, 7 and 1 straddle row boundaries
    blob = train_lm.blob_token_mask(x, OPENERS)
    with torch.no_grad():
        h = model(input_ids=x, return_pure_ce=True).final_hidden
    got = train_lm.blob_nll_sums(h, model.lm_head.weight, x, blob, softcap=30.0, chunk_tokens=chunk)
    ref = _reference_per_token(model, x)
    rb = blob[:, 1:].reshape(-1)
    assert 0 < int(rb.sum()) < rb.numel()
    assert int(got[3]) == int(rb.sum()) and int(got[2]) == int((~rb).sum())
    assert float(got[1]) == pytest.approx(float(ref[rb].sum()), rel=1e-5)
    assert float(got[0]) == pytest.approx(float(ref[~rb].sum()), rel=1e-5)


def test_ignored_targets_are_in_neither_subset():
    model = _model()
    x = _batches()[0].clone()
    x[1, 30] = -100  # an ignored label (not a valid model input, so only the hidden state of the clean batch is used)
    with torch.no_grad():
        h = model(input_ids=_batches()[0], return_pure_ce=True).final_hidden
    code_nll, blob_nll, n_code, n_blob = train_lm.blob_nll_sums(
        h, model.lm_head.weight, x, train_lm.blob_token_mask(x, OPENERS), chunk_tokens=13
    )
    assert int(n_code + n_blob) == x[:, 1:].numel() - 1


def test_bf16_chunked_softcap_split_recombines_to_val_loss_exactly():
    """The default config (chunked CE, softcap) in bf16 on CPU: the split must use the same arithmetic as val_loss."""
    model = _model(use_chunked_ce=True, logit_softcap=30.0).to(torch.bfloat16)
    res = train_lm.evaluate_val(model, _batches(), CPU, with_raw=True, blob_opener=OPENERS)
    n = res["val_tokens"]
    nll_code, nll_blob, n_code, n_blob = res["_raw_val_split"]
    assert int(n_code + n_blob) == n and n_blob > 0 and n_code > 0
    assert (nll_code + nll_blob) / n == pytest.approx(res["_raw_val_loss"], abs=1e-5)
    recombined = (res["val_loss_code"] * n_code + res["val_loss_blob"] * n_blob) / n
    assert recombined == pytest.approx(res["_raw_val_loss"], abs=2e-4)  # the keys are rounded to 4 places


def test_out_of_memory_switches_the_split_off_for_the_rest_of_the_run(monkeypatch):
    model = _model()
    state = train_lm.ValBlobSplit(OPENERS)
    plain = train_lm.evaluate_val(model, _batches(), CPU, with_raw=True)

    def boom(*a, **kw):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1 GiB")

    monkeypatch.setattr(train_lm, "blob_nll_sums", boom)
    res = train_lm.evaluate_val(model, _batches(), CPU, with_raw=True, blob_opener=state)
    assert "out of memory" in state.unavailable and res["val_split_blob_unavailable"] == state.unavailable
    assert "val_loss_code" not in res and res["_raw_val_loss"] == plain["_raw_val_loss"]
    monkeypatch.undo()  # the split would work again, but the run has switched it off
    again = train_lm.evaluate_val(model, _batches(), CPU, blob_opener=state)
    assert "val_loss_code" not in again and again["val_split_blob_unavailable"] == state.unavailable


def test_delta_head_models_report_the_split_as_unavailable():
    model = _model(use_delta_head=True)
    state = train_lm.ValBlobSplit(OPENERS)
    res = train_lm.evaluate_val(model, _batches(), CPU, blob_opener=state)
    assert "delta" in res["val_split_blob_unavailable"] and "val_loss_code" not in res


def test_run_config_key_may_change_on_resume():
    assert "val_split_blob" in train_lm.RESUME_FREE_POLICY_KEYS


@pytest.mark.parametrize("chunked", [True, False])
def test_final_hidden_is_only_kept_without_grad(chunked):
    # A training (grad-enabled) forward must not keep the normed hidden state alive past its own forward.
    model = _model(use_chunked_ce=chunked)
    x = _batches()[0]
    model.train()
    out = model(input_ids=x, labels=x)
    assert out.final_hidden is None
    model.eval()
    with torch.no_grad():
        out = model(input_ids=x, labels=x)
    assert out.final_hidden is not None
    assert tuple(out.final_hidden.shape[:2]) == tuple(x.shape)
