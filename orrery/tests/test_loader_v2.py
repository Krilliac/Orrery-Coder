"""CPU-only tests for the PinnedShardLoader v2 options: randomised first epoch, document shuffle, FIM."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery.data_pipeline import PinnedShardLoader, apply_fim_row

BOS = 1
FIM_IDS = (10, 11, 12)
SEQ = 16
BATCH = 4
NEED = SEQ * BATCH


def _make_corpus(path: Path, n_tokens: int = NEED * 31, seed: int = 0) -> np.ndarray:
    """Documents ``[BOS, 1000 + i, random tokens >= 100 ...]`` trimmed to a multiple of one batch."""
    rng = np.random.default_rng(seed)
    parts: list[np.ndarray] = []
    total = 0
    i = 0
    while total < n_tokens:
        length = int(rng.integers(6, 60))
        doc = np.concatenate(
            [[BOS, 1000 + i], rng.integers(100, 900, size=length - 2)]
        ).astype(np.uint16)
        parts.append(doc)
        total += doc.shape[0]
        i += 1
    arr = np.concatenate(parts)[:n_tokens].astype(np.uint16)
    arr.tofile(path)
    return arr


def _loader(path: Path, **kw) -> PinnedShardLoader:
    kw.setdefault("allow_epochs", True)
    return PinnedShardLoader(path, seq_len=SEQ, batch_size=BATCH, pin_memory=False, **kw)


def _batches(ld: PinnedShardLoader, n: int) -> list[torch.Tensor]:
    return [ld.next_batch("cpu")[0] for _ in range(n)]


def _split_docs(tokens: np.ndarray) -> list[tuple[int, ...]]:
    starts = sorted(set(np.flatnonzero(tokens == BOS).tolist()) | {0})
    ends = starts[1:] + [tokens.shape[0]]
    return [tuple(int(t) for t in tokens[s:e]) for s, e in zip(starts, ends)]


def test_flags_off_stream_identical_to_reference(tmp_path: Path):
    arr = _make_corpus(tmp_path / "t.bin").astype(np.int64)
    n = arr.shape[0]
    with _loader(tmp_path / "t.bin", epoch_seed=5) as ld:
        got = torch.cat([b.reshape(-1) for b in _batches(ld, 31 * 2)]).numpy()
        sd = ld.state_dict()
    assert np.array_equal(got[:n], arr)
    off = int(np.random.default_rng([5, 0, 1]).integers(0, n))
    assert np.array_equal(got[n:], np.roll(arr, -off))
    # Explicit defaults behave exactly like omitting the flags, and add no state keys.
    with _loader(
        tmp_path / "t.bin", epoch_seed=5, randomize_first_epoch=False, doc_shuffle=False, fim_rate=0.0
    ) as ld2:
        got2 = torch.cat([b.reshape(-1) for b in _batches(ld2, 31 * 2)]).numpy()
        assert ld2.state_dict() == sd
    assert np.array_equal(got, got2)
    assert "doc_shuffle" not in sd and "rows_yielded" not in sd and "randomize_first_epoch" not in sd


def test_randomize_first_epoch_differs_by_seed_and_is_a_rotation(tmp_path: Path):
    arr = _make_corpus(tmp_path / "t.bin").astype(np.int64)
    with _loader(tmp_path / "t.bin", epoch_seed=0) as a, _loader(tmp_path / "t.bin", epoch_seed=1) as b:
        assert torch.equal(a.next_batch("cpu")[0], b.next_batch("cpu")[0])  # flag off: seed-independent
    first = {}
    for seed in (0, 1, 2):
        with _loader(tmp_path / "t.bin", epoch_seed=seed, randomize_first_epoch=True) as ld:
            assert ld.epoch_offset == int(np.random.default_rng([seed, 0, 0]).integers(0, arr.shape[0]))
            first[seed] = ld.next_batch("cpu")[0].numpy()
            rest = torch.cat([ld.next_batch("cpu")[0].reshape(-1) for _ in range(30)]).numpy()
            full = np.concatenate([first[seed].reshape(-1), rest])
            assert np.array_equal(full, np.roll(arr, -ld.epoch_offset))
            assert ld.epoch == 0 and ld.cursor == arr.shape[0]
    assert not np.array_equal(first[0], first[1])
    assert not np.array_equal(first[0], first[2])


CONFIGS = {
    "randomize": dict(randomize_first_epoch=True),
    "doc_shuffle": dict(doc_shuffle=True),
    "fim": dict(fim_rate=0.7, fim_ids=FIM_IDS),
    "randomize_fim": dict(randomize_first_epoch=True, fim_rate=1.0),
    "doc_shuffle_fim": dict(doc_shuffle=True, fim_rate=0.5, fim_spm_rate=0.5),
}


@pytest.mark.parametrize("name", sorted(CONFIGS))
@pytest.mark.parametrize("split", [7, 30, 31, 45])
def test_resume_is_exact_mid_epoch_and_across_boundary(tmp_path: Path, name: str, split: int):
    _make_corpus(tmp_path / "t.bin")
    kw = dict(epoch_seed=3, **CONFIGS[name])
    total = 80  # > 2 epochs of 31 batches
    with _loader(tmp_path / "t.bin", **kw) as ref:
        expected = _batches(ref, total)
    with _loader(tmp_path / "t.bin", **kw) as first:
        head = _batches(first, split)
        sd = first.state_dict()
    # The resuming loader is built with a different constructor seed: the saved one must win.
    kw2 = dict(kw, epoch_seed=99)
    with _loader(tmp_path / "t.bin", **kw2) as second:
        second.load_state_dict(sd)
        tail = _batches(second, total - split)
    for e, g in zip(expected, head + tail):
        assert torch.equal(e, g)
    assert len(head + tail) == total


def test_doc_shuffle_serves_each_document_once_per_epoch(tmp_path: Path):
    arr = _make_corpus(tmp_path / "t.bin")
    original = sorted(_split_docs(arr))
    seen_orders = []
    with _loader(tmp_path / "t.bin", doc_shuffle=True, epoch_seed=4) as ld:
        for _epoch in range(3):
            tokens = torch.cat([b.reshape(-1) for b in _batches(ld, 31)]).numpy().astype(np.uint16)
            docs = _split_docs(tokens)
            assert sorted(docs) == original
            seen_orders.append(docs)
    assert seen_orders[0] != seen_orders[1]
    assert seen_orders[1] != seen_orders[2]
    assert seen_orders[0] != seen_orders[2]
    assert seen_orders[0] != _split_docs(arr)  # not the identity order
    # Seeds change the epoch-0 order too.
    with _loader(tmp_path / "t.bin", doc_shuffle=True, epoch_seed=5) as ld:
        other = _split_docs(torch.cat([b.reshape(-1) for b in _batches(ld, 31)]).numpy().astype(np.uint16))
    assert other != seen_orders[0] and sorted(other) == original


def test_doc_shuffle_head_before_first_bos_is_its_own_unit(tmp_path: Path):
    arr = np.concatenate(
        [np.arange(200, 220), _make_corpus(tmp_path / "base.bin", NEED * 8)[:]]
    )[: NEED * 8].astype(np.uint16)
    arr.tofile(tmp_path / "t.bin")
    head = list(range(200, 220))
    with _loader(tmp_path / "t.bin", doc_shuffle=True, epoch_seed=2) as ld:
        tokens = torch.cat([b.reshape(-1) for b in _batches(ld, 8)]).numpy().astype(np.uint16)
    assert np.array_equal(np.sort(tokens), np.sort(arr))
    runs = [i for i in range(tokens.shape[0] - 19) if tokens[i : i + 20].tolist() == head]
    assert len(runs) == 1  # the headless unit stays contiguous
    assert not np.array_equal(tokens, arr)


def test_doc_shuffle_index_build_is_fast_on_58m_tokens(tmp_path: Path):
    n = 58_000_000
    arr = np.full(n, 500, dtype=np.uint16)
    arr[::500] = BOS
    path = tmp_path / "big.bin"
    arr.tofile(path)
    del arr
    t0 = time.perf_counter()
    ld = PinnedShardLoader(
        path, seq_len=SEQ, batch_size=BATCH, pin_memory=False, doc_shuffle=True, known_sha256=["0" * 64]
    )
    elapsed = time.perf_counter() - t0
    try:
        assert elapsed < 2.0, elapsed
        assert ld._doc_starts is not None and ld._doc_starts.shape[0] == n // 500
        assert int(ld._doc_lens.sum()) == n
    finally:
        ld.close()


def test_state_mismatch_on_doc_shuffle_is_rejected(tmp_path: Path):
    _make_corpus(tmp_path / "t.bin")
    with _loader(tmp_path / "t.bin", doc_shuffle=True) as a:
        sd = a.state_dict()
    with _loader(tmp_path / "t.bin") as b:
        with pytest.raises(ValueError, match="doc_shuffle"):
            b.load_state_dict(sd)


@pytest.mark.parametrize("name", sorted(CONFIGS))
@pytest.mark.parametrize("split", [1, 31, 32, 33, 63, 64])
def test_resume_exact_when_batches_straddle_epoch_boundary(tmp_path: Path, name: str, split: int):
    # shard_len is not a multiple of one batch, so some batch spans two epochs.
    arr = _make_corpus(tmp_path / "t.bin", NEED * 31 + 37)
    assert arr.shape[0] % NEED != 0
    kw = dict(epoch_seed=3, **CONFIGS[name])
    total = 70
    with _loader(tmp_path / "t.bin", **kw) as ref:
        expected = _batches(ref, total)
    with _loader(tmp_path / "t.bin", **kw) as first:
        head = _batches(first, split)
        sd = first.state_dict()
    with _loader(tmp_path / "t.bin", **dict(kw, epoch_seed=99)) as second:
        second.load_state_dict(sd)
        tail = _batches(second, total - split)
    for e, g in zip(expected, head + tail):
        assert torch.equal(e, g)


def test_doc_shuffle_epoch_with_straddling_batch_serves_each_document_once(tmp_path: Path):
    arr = _make_corpus(tmp_path / "t.bin", NEED * 31 + 37)
    n = arr.shape[0]
    original = sorted(_split_docs(arr))
    with _loader(tmp_path / "t.bin", doc_shuffle=True, epoch_seed=4) as ld:
        stream = torch.cat([b.reshape(-1) for b in _batches(ld, 70)]).numpy().astype(np.uint16)
    for e in range(2):
        assert sorted(_split_docs(stream[e * n : (e + 1) * n])) == original


def test_doc_index_across_multiple_files_and_ranks(tmp_path: Path):
    a = _make_corpus(tmp_path / "a.bin", NEED * 10, seed=1)
    b = _make_corpus(tmp_path / "b.bin", NEED * 10 + 5, seed=2)
    full = np.concatenate([a, b])
    for rank in (0, 1):
        kw = dict(doc_shuffle=True, worker_rank=rank, world_size=2, epoch_seed=6)
        with PinnedShardLoader(
            [tmp_path / "a.bin", tmp_path / "b.bin"], seq_len=SEQ, batch_size=BATCH, pin_memory=False,
            allow_epochs=True, **kw,
        ) as ld:
            sl = full[ld.shard_start : ld.shard_end]
            starts = np.flatnonzero(sl == BOS)
            expect = np.unique(np.concatenate([[0], starts]))
            assert np.array_equal(np.sort(ld._doc_starts), expect)
            assert int(ld._doc_lens.sum()) == sl.shape[0]
            sd = ld.state_dict()
            ld.next_batch("cpu")
            ref_next = ld.next_batch("cpu")[0]
        with PinnedShardLoader(
            [tmp_path / "a.bin", tmp_path / "b.bin"], seq_len=SEQ, batch_size=BATCH, pin_memory=False,
            allow_epochs=True, **kw,
        ) as ld2:
            ld2.load_state_dict(sd)
            ld2.next_batch("cpu")
            assert torch.equal(ld2.next_batch("cpu")[0], ref_next)


def test_bos_id_mismatch_and_fim_rate_mismatch_rejected(tmp_path: Path):
    _make_corpus(tmp_path / "t.bin")
    with _loader(tmp_path / "t.bin", doc_shuffle=True, bos_id=1) as a:
        sd = a.state_dict()
    with _loader(tmp_path / "t.bin", doc_shuffle=True, bos_id=2) as b:
        with pytest.raises(ValueError, match="bos_id"):
            b.load_state_dict(sd)
    with _loader(tmp_path / "t.bin", fim_rate=0.5) as c:
        csd = c.state_dict()
    with _loader(tmp_path / "t.bin", fim_rate=0.25) as d:
        with pytest.raises(ValueError, match="fim_rate"):
            d.load_state_dict(csd)
    with _loader(tmp_path / "t.bin") as e:
        with pytest.raises(ValueError, match="fim_rate"):
            e.load_state_dict(csd)


def test_rows_yielded_falls_back_to_tokens_yielded(tmp_path: Path):
    _make_corpus(tmp_path / "t.bin")
    kw = dict(fim_rate=0.7, epoch_seed=3)
    with _loader(tmp_path / "t.bin", **kw) as ref:
        expected = _batches(ref, 12)
        pass
    with _loader(tmp_path / "t.bin", **kw) as first:
        head = _batches(first, 5)
        sd = first.state_dict()
    del sd["rows_yielded"]
    with _loader(tmp_path / "t.bin", **kw) as second:
        second.load_state_dict(sd)
        tail = _batches(second, 7)
    for e, g in zip(expected, head + tail):
        assert torch.equal(e, g)


def test_fim_ids_must_not_collide_with_bos_or_overflow(tmp_path: Path):
    _make_corpus(tmp_path / "t.bin")
    with pytest.raises(ValueError, match="fim_ids"):
        _loader(tmp_path / "t.bin", fim_rate=0.5, fim_ids=(10, 1, 12), bos_id=1)
    with pytest.raises(ValueError, match="fim_ids"):
        _loader(tmp_path / "t.bin", fim_rate=0.5, fim_ids=(10, 11, 70000))


# ---- apply_fim_row ----------------------------------------------------------------------------------------


def _segment(n: int = 40, base: int = 100) -> np.ndarray:
    return np.arange(base, base + n, dtype=np.int64)


def _expected_cuts(seed: int, length: int) -> tuple[int, int, bool, float]:
    rng = np.random.default_rng(seed)
    gate = rng.random()
    a, b = sorted(int(x) for x in rng.integers(0, length + 1, size=2))
    spm = bool(rng.random() < 0.5)
    return a, b, spm, gate


@pytest.mark.parametrize("seed", range(12))
def test_fim_row_reconstructs_and_orders_sentinels(seed: int):
    seg = _segment()
    row = np.concatenate([[BOS], seg, [BOS], _segment(5, 300)]).astype(np.int64)
    original = row.copy()
    pre, suf, mid = FIM_IDS
    out = apply_fim_row(
        row, np.random.default_rng(seed), fim_rate=1.0, fim_spm_rate=0.5, fim_ids=FIM_IDS, bos_id=BOS
    )
    assert np.array_equal(row, original)  # input untouched
    assert out.shape == row.shape and out.dtype == row.dtype
    a, b, spm, _ = _expected_cuts(seed, seg.shape[0])
    prefix, middle, suffix = seg[:a], seg[a:b], seg[b:]
    if spm:
        body = [pre, suf, *suffix, mid, *prefix, *middle]
    else:
        body = [pre, *prefix, suf, *suffix, mid, *middle]
    expected = np.array([BOS, *body], dtype=np.int64)
    n_intact = expected.shape[0]  # the first segment is fully inside the truncated row
    assert np.array_equal(out[:n_intact], expected)
    # prefix + middle + suffix reconstructs the segment
    i_mid = int(np.flatnonzero(out == mid)[0])
    i_suf = int(np.flatnonzero(out == suf)[0])
    after_mid = out[i_mid + 1 : n_intact]
    if spm:
        got_suffix = out[i_suf + 1 : i_mid]
        assert np.array_equal(np.concatenate([after_mid, got_suffix]), seg)
        assert middle.tolist() == after_mid[prefix.shape[0] :].tolist()
    else:
        got_prefix = out[2:i_suf]
        got_suffix = out[i_suf + 1 : i_mid]
        assert np.array_equal(np.concatenate([got_prefix, after_mid, got_suffix]), seg)
        # no middle token appears before the <mid> sentinel
        assert not (set(out[:i_mid].tolist()) & set(after_mid.tolist()))
        assert np.array_equal(after_mid, middle)
    # the short second segment is untouched (up to the truncation of the grown row)
    assert out[n_intact] == BOS


def test_fim_row_no_middle_before_mid_sentinel_psm_and_spm():
    seg = _segment(50)
    for spm_rate in (0.0, 1.0):
        out = apply_fim_row(
            np.concatenate([[BOS], seg]).astype(np.int64),
            np.random.default_rng(1),
            fim_rate=1.0,
            fim_spm_rate=spm_rate,
            fim_ids=FIM_IDS,
            bos_id=BOS,
        )
        a, b, _, _ = _expected_cuts(1, 50)
        middle = set(seg[a:b].tolist())
        i_mid = int(np.flatnonzero(out == FIM_IDS[2])[0])
        before = set(out[:i_mid].tolist())
        assert not (before & middle)
        assert out.shape[0] == 51
        assert out[0] == BOS and out[1] == FIM_IDS[0]


def test_fim_row_without_leading_bos_and_short_segments_and_rate_zero():
    seg = _segment(30)
    row = np.concatenate([seg, [BOS], _segment(10, 400)]).astype(np.int64)
    out = apply_fim_row(row, np.random.default_rng(0), fim_rate=1.0, fim_ids=FIM_IDS, bos_id=BOS)
    assert out[0] == FIM_IDS[0]  # headless segment is rewritten from its first token
    assert out.shape == row.shape
    # fim_rate=0: identity (same object, nothing drawn)
    rng = np.random.default_rng(0)
    state_before = rng.bit_generator.state
    assert apply_fim_row(row, rng, fim_rate=0.0, fim_ids=FIM_IDS, bos_id=BOS) is row
    assert rng.bit_generator.state == state_before
    # all segments shorter than 16 tokens: identity even at rate 1
    short = np.array([BOS, 100, 101, BOS, 102, 103, 104], dtype=np.int64)
    assert apply_fim_row(short, np.random.default_rng(0), fim_rate=1.0, fim_ids=FIM_IDS, bos_id=BOS) is short


def test_fim_in_loader_keeps_shape_alias_and_rewrites_rows(tmp_path: Path):
    arr = _make_corpus(tmp_path / "t.bin")
    with _loader(tmp_path / "t.bin", fim_rate=1.0, epoch_seed=2) as ld, _loader(tmp_path / "t.bin") as plain:
        x, y = ld.next_batch("cpu")
        px, _ = plain.next_batch("cpu")
        assert x.shape == (BATCH, SEQ) and y is x
        assert not torch.equal(x, px)
        assert (x == FIM_IDS[0]).any() and (x == FIM_IDS[2]).any()
        # same seed -> same output; different seed -> different output
    with _loader(tmp_path / "t.bin", fim_rate=1.0, epoch_seed=2) as again:
        x2, _ = again.next_batch("cpu")
    assert torch.equal(x, x2)
    with _loader(tmp_path / "t.bin", fim_rate=1.0, epoch_seed=3) as other:
        x3, _ = other.next_batch("cpu")
    assert not torch.equal(x, x3)
    # fim_rate=0 is bit-identical to no FIM
    with _loader(tmp_path / "t.bin", fim_rate=0.0) as zero, _loader(tmp_path / "t.bin") as plain2:
        assert torch.equal(zero.next_batch("cpu")[0], plain2.next_batch("cpu")[0])
    assert arr.shape[0] == NEED * 31


def test_invalid_flag_values_rejected(tmp_path: Path):
    _make_corpus(tmp_path / "t.bin")
    for kw in (dict(fim_rate=1.5), dict(fim_spm_rate=-0.1), dict(fim_ids=(1, 2)), dict(fim_ids=(5, 5, 6)), dict(bos_id=70000)):
        with pytest.raises(ValueError):
            _loader(tmp_path / "t.bin", **kw)
