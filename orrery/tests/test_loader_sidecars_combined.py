"""CPU-only combined acceptance test for the PinnedShardLoader per-token sidecar series (plan L-SC, C2-5, C4-4, C5-PK).

The fixture shards carry documents ``[BOS, id, tokens..., EOS]`` and a per-token sidecar ``echo = (tok * 37) & 0xFF``,
so any position of any batch can be checked against its token. The file grows with each landed step; every test is
CPU only and needs no tokenizer.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery.data_pipeline import PinnedShardLoader, SidecarSpec, apply_fim_row  # noqa: E402,F401

BOS = 1
EOS = 2
FIM_IDS = (10, 11, 12)
SEQ = 16
BATCH = 4
NEED = SEQ * BATCH
N_TOKENS = NEED * 31


def make_corpus_shards(tmp: Path, n_shards: int = 2, seed: int = 0, n_tokens: int = N_TOKENS) -> list[Path]:
    """Documents ``[BOS, 1000 + i, random ids in [100, 900), EOS]`` split over ``n_shards`` files of equal size."""
    rng = np.random.default_rng(seed)
    per = n_tokens // n_shards
    paths: list[Path] = []
    i = 0
    for s in range(n_shards):
        parts: list[np.ndarray] = []
        total = 0
        while total < per:
            length = int(rng.integers(6, 60))
            body = rng.integers(100, 900, size=length - 3)
            doc = np.concatenate([[BOS, 1000 + i], body, [EOS]]).astype(np.uint16)
            parts.append(doc)
            total += doc.shape[0]
            i += 1
        arr = np.concatenate(parts)[:per].astype(np.uint16)
        p = tmp / f"train_{s:03d}.bin"
        arr.tofile(p)
        paths.append(p)
    return paths


def echo_of(tokens: np.ndarray) -> np.ndarray:
    return ((tokens.astype(np.int64) * 37) & 0xFF).astype(np.uint8)


def write_echo_sidecars(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        toks = np.fromfile(p, dtype="<u2")
        q = p.with_suffix(".echo.bin")
        echo_of(toks).tofile(q)
        out.append(q)
    return out


def batch_hash(batches: list[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for b in batches:
        h.update(b.numpy().astype("<i8").tobytes())
    return h.hexdigest()


def plain_batches(paths, seed: int, n: int = 40, **kw) -> list[torch.Tensor]:
    with PinnedShardLoader(paths, seq_len=SEQ, batch_size=BATCH, pin_memory=False, allow_epochs=True,
                           epoch_seed=seed, **kw) as ld:
        return [ld.next_batch("cpu")[0] for _ in range(n)]


# Golden hashes of the batches PinnedShardLoader produced at 116ae03 (before the sidecar change), computed from
# ``make_corpus_shards(tmp, seed=7)`` with ``plain_batches``; sidecar-free loaders must reproduce them.
GOLDEN_CONFIGS = {
    "plain": {},
    "randomize_first_epoch": {"randomize_first_epoch": True},
    "doc_shuffle": {"doc_shuffle": True},
    "fim": {"fim_rate": 0.5, "fim_ids": FIM_IDS, "eos_id": EOS},
    "doc_shuffle_fim": {"doc_shuffle": True, "fim_rate": 0.5, "fim_ids": FIM_IDS, "eos_id": EOS},
}
GOLDEN: dict[str, str] = {
    "plain/0": "ddcb2d44645870bf4b46a29b77f3cb63b64c902106cbf86fb509bcdf37aa67e3",
    "plain/1": "d6a767b8e668050e09696618fbb64f1a32da19ead380bd6a818d96d6ef2ac733",
    "plain/2": "4a6d375d5b0670c6178d4806bd909a7291b5af7ef6f88725bf73c1f253b63b3f",
    "randomize_first_epoch/0": "5832f182c283bffc07f4bf659ae6425dbf33b6a25b02b4c5b74b2dab2aed5781",
    "randomize_first_epoch/1": "ae14c6762f0170b04013c8429dece8d763d88a5b2730cdef6f52af1a0fc7ad8f",
    "randomize_first_epoch/2": "24d7ac780e668c402a915e39ef992ebd8a18b6a55e8ce30f4f4702b420c24cd0",
    "doc_shuffle/0": "a03bbd296bafcc9b358245bb2fba12961ea5be8eed62bf53a16b0ce8b2a1f177",
    "doc_shuffle/1": "33e62ddb5284c32efcb27b47c61c35a3e7bfc53eb4a2e81b69aa7df1fc6e3f34",
    "doc_shuffle/2": "d577908200157b000f5dc111bab69120f761f70601ba98866154f6f49532697c",
    "fim/0": "2e87889fa9be1d95dfff93844d4bfed34e2c125ceeb2a0f72b2a6295d09909b6",
    "fim/1": "8496dfbb3d56a0f01aab94789e1915238b47721643cc0897a1bf1578f9d64e24",
    "fim/2": "ed038184c78466e6ebe48be7fe27ecf47e0ed4251c41df095c37b2ab4dbcec09",
    "doc_shuffle_fim/0": "2967d25637b1ec31bbd943598f678f01b01981ad4fd2bcc0cc2ccf0749edd9a1",
    "doc_shuffle_fim/1": "abed4fbfc76192c77c00fb905bbdda3e6bd5e1c500ae8be4583ed68e76e9957f",
    "doc_shuffle_fim/2": "8805dea178b46cc2b57eb603627603ccabcfadb40d6b4ca5a9f4945f0946a0b2",
}


# ---------------------------------------------------------------------------------------------------------------
# L-SC: sidecar abstraction
# ---------------------------------------------------------------------------------------------------------------
SSEQ = 96  # long enough that rows hold FIM-eligible segments (body >= 16)
SBATCH = 2
FILL_INS = 0xAA
SIDE_FIM = {"fim_ids": FIM_IDS, "eos_id": EOS}


@pytest.fixture()
def shards(tmp_path: Path) -> list[Path]:
    return make_corpus_shards(tmp_path, seed=7)


def _specs(paths: list[Path], **kw) -> dict[str, SidecarSpec]:
    return {"echo": SidecarSpec(write_echo_sidecars(paths), fill_inserted=FILL_INS, **kw)}


def _sc_loader(paths, seed: int = 0, *, sidecars=True, rank: int = 0, world: int = 1, **kw) -> PinnedShardLoader:
    return PinnedShardLoader(
        paths, seq_len=SSEQ, batch_size=SBATCH, pin_memory=False, allow_epochs=True, epoch_seed=seed,
        worker_rank=rank, world_size=world, sidecars=_specs(paths) if sidecars else None, **kw,
    )


def _check_echo(x: torch.Tensor, side: dict[str, torch.Tensor], fim: bool) -> int:
    e = side["echo"]
    assert e.dtype == torch.uint8 and e.shape == x.shape
    xs = x.numpy()
    es = e.numpy()
    inserted = np.isin(xs, FIM_IDS) if fim else np.zeros_like(xs, dtype=bool)
    assert np.array_equal(es[~inserted], echo_of(xs[~inserted]))
    assert (es[inserted] == FILL_INS).all()
    return int(inserted.sum())


@pytest.mark.parametrize("name", sorted(GOLDEN_CONFIGS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_sidecars_reproduces_baseline_batches(shards, name, seed):
    assert batch_hash(plain_batches(shards, seed, **GOLDEN_CONFIGS[name])) == GOLDEN[f"{name}/{seed}"]


@pytest.mark.parametrize("doc_shuffle", [False, True])
@pytest.mark.parametrize("fim_rate", [0.0, 0.5])
@pytest.mark.parametrize("rank,world", [(0, 1), (1, 2)])
def test_echo_matches_everywhere_and_tokens_unchanged(shards, doc_shuffle, fim_rate, rank, world):
    kw = dict(doc_shuffle=doc_shuffle, fim_rate=fim_rate, **SIDE_FIM)
    with _sc_loader(shards, 3, rank=rank, world=world, **kw) as ld, \
            _sc_loader(shards, 3, sidecars=False, rank=rank, world=world, **kw) as ref:
        n_inserted = 0
        for _ in range(60):  # wraps the epoch several times
            x, y, side = ld.next_batch("cpu")
            rx, ry = ref.next_batch("cpu")
            assert torch.equal(x, rx), "sidecars must not change the token stream"
            assert y is x
            n_inserted += _check_echo(x, side, fim_rate > 0)
        assert (n_inserted > 0) == (fim_rate > 0), "the fixture must exercise inserted sentinels iff FIM is on"


@pytest.mark.parametrize("doc_shuffle", [False, True])
@pytest.mark.parametrize("fim_rate", [0.0, 0.5])
def test_resume_mid_epoch_equals_uninterrupted(shards, doc_shuffle, fim_rate):
    kw = dict(doc_shuffle=doc_shuffle, fim_rate=fim_rate, **SIDE_FIM)

    def run(ld, n):
        h = hashlib.sha256()
        for _ in range(n):
            x, _, side = ld.next_batch("cpu")
            h.update(x.numpy().tobytes() + side["echo"].numpy().tobytes())
        return h

    with _sc_loader(shards, 5, **kw) as full:
        want = run(full, 40).hexdigest()
    with _sc_loader(shards, 5, **kw) as a:
        h = run(a, 13)
        state = a.state_dict()
    assert state["sidecars"] == a.sidecar_sha256 and set(state["sidecars"]) == {"echo"}
    with _sc_loader(shards, 5, **kw) as b:
        b.load_state_dict(state)
        for _ in range(27):
            x, _, side = b.next_batch("cpu")
            h.update(x.numpy().tobytes() + side["echo"].numpy().tobytes())
    assert h.hexdigest() == want


def test_state_without_sidecars_is_unchanged_and_mismatch_refuses(shards, tmp_path):
    with _sc_loader(shards, sidecars=False) as plain:
        plain.next_batch("cpu")
        assert "sidecars" not in plain.state_dict()
        plain_state = plain.state_dict()
    with _sc_loader(shards) as ld:
        ld.next_batch("cpu")
        state = ld.state_dict()
        with pytest.raises(ValueError, match="Sidecar mismatch"):
            ld.load_state_dict(plain_state)
    with _sc_loader(shards, sidecars=False) as plain2:
        with pytest.raises(ValueError, match="Sidecar mismatch"):
            plain2.load_state_dict(state)
    # a different sidecar content under the same name refuses (mutation)
    other = write_echo_sidecars(shards)
    raw = bytearray(other[0].read_bytes())
    raw[0] ^= 0xFF
    other[0].write_bytes(bytes(raw))
    with PinnedShardLoader(shards, seq_len=SSEQ, batch_size=SBATCH, pin_memory=False, allow_epochs=True,
                           sidecars={"echo": SidecarSpec(other, fill_inserted=FILL_INS)}) as changed:
        with pytest.raises(ValueError, match="Sidecar mismatch"):
            changed.load_state_dict(state)


def test_sidecar_length_and_count_mismatch_refuse(shards):
    side = write_echo_sidecars(shards)
    short = side[0].read_bytes()[:-1]
    side[0].write_bytes(short)
    _sc_loader(shards, sidecars=False).close()  # control: the plain loader still opens
    with pytest.raises(ValueError, match="one byte per token"):
        PinnedShardLoader(shards, seq_len=SEQ, batch_size=BATCH, pin_memory=False,
                          sidecars={"echo": SidecarSpec(side)})
    with pytest.raises(ValueError, match="files for"):
        PinnedShardLoader(shards, seq_len=SEQ, batch_size=BATCH, pin_memory=False,
                          sidecars={"echo": SidecarSpec(side[:1])})


def test_apply_fim_row_src_index_is_a_faithful_permutation():
    rng0 = np.random.default_rng(0)
    for trial in range(200):
        n = 64
        row = np.concatenate([[BOS], rng0.integers(100, 900, size=n - 2), [EOS]]).astype(np.uint16)
        a = apply_fim_row(row, np.random.default_rng(trial), fim_rate=1.0, fim_ids=FIM_IDS, eos_id=EOS)
        b, src = apply_fim_row(row, np.random.default_rng(trial), fim_rate=1.0, fim_ids=FIM_IDS, eos_id=EOS,
                               return_src_index=True)
        assert np.array_equal(a, b) and src.shape == (n,) and src.dtype == np.int64
        copied = src >= 0
        assert np.array_equal(b[copied], row[src[copied]])
        assert np.isin(b[~copied], FIM_IDS).all()
        assert len(set(src[copied].tolist())) == int(copied.sum()), "each source position is used at most once"
    row = np.arange(100, 108, dtype=np.uint16)
    out, src = apply_fim_row(row, np.random.default_rng(0), fim_rate=1.0, return_src_index=True)
    assert out is row and np.array_equal(src, np.arange(8))


# ---------------------------------------------------------------------------------------------------------------
# C2-5: AST FIM mode
# ---------------------------------------------------------------------------------------------------------------
from orrery.data_pipeline import ast_spans_in_marks  # noqa: E402

# (start, end_inclusive, kind) in doc-relative positions (0 = BOS); outer span with two nested children.
AST_SPANS = ((3, 12, 1), (5, 8, 2), (9, 11, 3))


def ast_marks_for(tokens: np.ndarray) -> np.ndarray:
    marks = np.zeros(tokens.shape[0], dtype=np.uint8)
    starts = np.flatnonzero(tokens == BOS)
    ends = np.append(starts[1:], tokens.shape[0])
    for s0, e0 in zip(starts.tolist(), ends.tolist()):
        if e0 - s0 < 16:
            continue
        for a, b, kind in AST_SPANS:
            marks[s0 + a] |= kind
            marks[s0 + b] |= kind << 3
    return marks


def write_ast_sidecars(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        q = p.with_suffix(".astb")
        ast_marks_for(np.fromfile(p, dtype="<u2")).tofile(q)
        out.append(q)
    return out


def _ast_specs(paths: list[Path]) -> dict[str, SidecarSpec]:
    return {
        "echo": SidecarSpec(write_echo_sidecars(paths), fill_inserted=FILL_INS),
        "ast": SidecarSpec(write_ast_sidecars(paths), fill_inserted=0),
    }


def _ast_loader(paths, seed=0, **kw) -> PinnedShardLoader:
    kw.setdefault("fim_mode", "ast")
    kw.setdefault("fim_rate", 1.0)
    kw.setdefault("fim_ast_fraction", 1.0)
    return PinnedShardLoader(
        paths, seq_len=SSEQ, batch_size=SBATCH, pin_memory=False, allow_epochs=True, epoch_seed=seed,
        sidecars=_ast_specs(paths), fim_ids=FIM_IDS, eos_id=EOS, **kw,
    )


def _doc_row(n: int = 40, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.concatenate([[BOS, 1000], rng.integers(100, 900, size=n - 3), [EOS]]).astype(np.uint16)


def test_ast_spans_in_marks_stack_matches_and_ignores_unmatched():
    m = np.zeros(20, dtype=np.uint8)
    m[2] |= 1; m[9] |= 1 << 3        # span 2..9 kind 1
    m[4] |= 2; m[6] |= 2 << 3        # nested kind 2
    m[11] |= 3 << 3                  # end with an empty stack: ignored
    m[13] |= 1                       # start that never closes: ignored
    m[15] |= 5; m[15] |= 5 << 3      # one-token span
    assert ast_spans_in_marks(m) == [(4, 7), (2, 10), (15, 16)]
    m2 = np.zeros(4, dtype=np.uint8)
    m2[0] |= 1; m2[3] |= 1 << 3      # covers everything: dropped
    assert ast_spans_in_marks(m2) == []
    m3 = np.zeros(10, dtype=np.uint8)
    m3[1] |= 1; m3[5] |= 2 << 3      # end kind differs from the stack top: ignored
    assert ast_spans_in_marks(m3) == []


def test_random_mode_is_bit_identical_with_and_without_the_new_arguments():
    for trial in range(100):
        row = _doc_row(48, trial)
        base = apply_fim_row(row, np.random.default_rng(trial), fim_rate=1.0, fim_ids=FIM_IDS, eos_id=EOS)
        same = apply_fim_row(row, np.random.default_rng(trial), fim_rate=1.0, fim_ids=FIM_IDS, eos_id=EOS,
                             fim_mode="random", ast_marks=ast_marks_for(row), ast_fraction=1.0)
        assert np.array_equal(base, same)


def test_ast_middle_is_exactly_one_marked_span_and_eos_invariant_holds():
    stats: dict[str, int] = {}
    seen = set()
    # document A (37 tokens, ends with <eos>) + a 3-token fragment: the +3 tokens of the rewrite push out only the fragment
    row = np.concatenate([_doc_row(37, 1), np.array([BOS, 2000, 300], dtype=np.uint16)])
    marks = ast_marks_for(row)
    for trial in range(300):
        out = apply_fim_row(row, np.random.default_rng(trial), fim_rate=1.0, fim_spm_rate=0.0, fim_ids=FIM_IDS,
                            eos_id=EOS, fim_mode="ast", ast_fraction=1.0, ast_marks=marks, stats=stats)  # PSM layout
        pre, suf, mid = FIM_IDS
        o = out.tolist()
        imid = o.index(mid)
        assert EOS not in o[:imid], "<eos> must never precede <mid>"
        tail = o[imid + 1:]
        middle = tail[: tail.index(EOS)]
        starts_at = next(i for i in range(len(row)) if row[i:i + len(middle)].tolist() == middle)
        assert any(starts_at == a and starts_at + len(middle) - 1 == b for a, b, _ in AST_SPANS), (starts_at, len(middle))
        seen.add((starts_at, len(middle)))
    assert stats["ast_attempts"] == 300 and stats.get("ast_fallbacks", 0) == 0
    assert len(seen) == 3, "all three marked spans must be chosen at some point"


def test_ast_fallback_when_no_marks_is_counted_and_still_valid():
    stats: dict[str, int] = {}
    row = _doc_row(40, 2)
    zero = np.zeros(row.shape[0], dtype=np.uint8)
    out = apply_fim_row(row, np.random.default_rng(1), fim_rate=1.0, fim_ids=FIM_IDS, eos_id=EOS,
                        fim_mode="ast", ast_fraction=1.0, ast_marks=zero, stats=stats)
    assert stats == {"ast_attempts": 1, "ast_fallbacks": 1}
    assert out.shape == row.shape and set(FIM_IDS) <= set(out.tolist())


def test_ast_mode_without_marks_or_sidecar_is_a_hard_error(shards):
    with pytest.raises(ValueError, match="needs ast_marks"):
        apply_fim_row(_doc_row(), np.random.default_rng(0), fim_rate=1.0, fim_mode="ast")
    with pytest.raises(ValueError, match="AST-span sidecar"):
        PinnedShardLoader(shards, seq_len=SSEQ, batch_size=SBATCH, pin_memory=False, fim_mode="ast", fim_rate=0.5)
    with pytest.raises(ValueError, match="AST-span sidecar"):
        PinnedShardLoader(shards, seq_len=SSEQ, batch_size=SBATCH, pin_memory=False, fim_mode="ast",
                          sidecars={"echo": SidecarSpec(write_echo_sidecars(shards))})
    with pytest.raises(ValueError, match="fim_mode"):
        PinnedShardLoader(shards, seq_len=SSEQ, batch_size=SBATCH, pin_memory=False, fim_mode="nope")


def _segments(row: list[int]) -> list[list[int]]:
    cuts = [i for i, t in enumerate(row) if t == BOS]
    if not cuts or cuts[0] != 0:
        cuts.insert(0, 0)
    return [row[a:b] for a, b in zip(cuts, cuts[1:] + [len(row)])]


@pytest.mark.parametrize("doc_shuffle", [False, True])
def test_ast_loader_sidecars_follow_tokens_eos_invariant_and_resume(shards, doc_shuffle):
    kw = dict(doc_shuffle=doc_shuffle, fim_ast_fraction=0.9)
    with _ast_loader(shards, 4, **kw) as full:
        want = []
        for _ in range(50):
            x, _, side = full.next_batch("cpu")
            want.append((x.numpy().copy(), side["echo"].numpy().copy(), side["ast"].numpy().copy()))
            inserted = np.isin(x.numpy(), FIM_IDS)
            assert np.array_equal(side["echo"].numpy()[~inserted], echo_of(x.numpy()[~inserted]))
            assert (side["ast"].numpy()[inserted] == 0).all()
            for row in x.tolist():
                for seg in _segments(row):
                    if FIM_IDS[2] in seg and EOS in seg:
                        assert seg.index(EOS) > seg.index(FIM_IDS[2]), "<eos> must follow <mid>"
        assert full.fim_ast_stats["ast_attempts"] > 0
        share = full.fim_ast_fallback_share
    assert 0.0 <= share < 1.0
    with _ast_loader(shards, 4, **kw) as a:
        for _ in range(17):
            a.next_batch("cpu")
        state = a.state_dict()
    assert state["fim_mode"] == "ast" and state["fim_ast_sha256"] == a.sidecar_sha256["ast"]
    with _ast_loader(shards, 4, **kw) as b:
        b.load_state_dict(state)
        for k in range(17, 50):
            x, _, side = b.next_batch("cpu")
            assert np.array_equal(x.numpy(), want[k][0]) and np.array_equal(side["ast"].numpy(), want[k][2])
    with _ast_loader(shards, 4, **kw) as c:
        with pytest.raises(ValueError, match="AST FIM setting mismatch"):
            c.load_state_dict({**state, "fim_ast_fraction": 0.5})
    with _ast_loader(shards, 4, fim_mode="random", **{k: v for k, v in kw.items()}) as d:
        with pytest.raises(ValueError, match="fim_mode mismatch"):
            d.load_state_dict(state)


def test_ast_fallback_share_warns_once_above_half(shards):
    zero = []
    for q in write_ast_sidecars(shards):
        np.zeros(q.stat().st_size, dtype=np.uint8).tofile(q)
        zero.append(q)
    specs = {"ast": SidecarSpec(zero)}
    with PinnedShardLoader(shards, seq_len=SSEQ, batch_size=SBATCH, pin_memory=False, allow_epochs=True,
                           fim_rate=1.0, fim_mode="ast", fim_ast_fraction=1.0, fim_ids=FIM_IDS, eos_id=EOS,
                           sidecars=specs) as ld:
        with pytest.warns(RuntimeWarning, match="fell back to random cuts") as rec:
            for _ in range(200):
                ld.next_batch("cpu")
        assert len([w for w in rec if "fell back" in str(w.message)]) == 1
        assert ld.fim_ast_fallback_share == 1.0


# ---------------------------------------------------------------------------------------------------------------
# C4-4: loss-mask sidecar
# ---------------------------------------------------------------------------------------------------------------
def lossmask_for(tokens: np.ndarray) -> np.ndarray:
    """Every third document (by its id token 1000 + i) has the tokens with ``tok % 4 == 0`` unsupervised."""
    mask = np.ones(tokens.shape[0], dtype=np.uint8)
    starts = np.flatnonzero(tokens == BOS)
    ends = np.append(starts[1:], tokens.shape[0])
    for s0, e0 in zip(starts.tolist(), ends.tolist()):
        if e0 - s0 >= 2 and (int(tokens[s0 + 1]) - 1000) % 3 == 0:
            seg = tokens[s0:e0]
            mask[s0:e0] = (seg % 4 != 0).astype(np.uint8)
    return mask


def write_mask_sidecars(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        q = p.with_suffix(".lossmask.bin")
        lossmask_for(np.fromfile(p, dtype="<u2")).tofile(q)
        out.append(q)
    return out


def _mask_loader(paths, seed=0, **kw) -> PinnedShardLoader:
    kw.setdefault("fim_rate", 0.5)
    return PinnedShardLoader(
        paths, seq_len=SSEQ, batch_size=SBATCH, pin_memory=False, allow_epochs=True, epoch_seed=seed,
        sidecars={"echo": SidecarSpec(write_echo_sidecars(paths), fill_inserted=FILL_INS),
                  "mask": SidecarSpec(write_mask_sidecars(paths), fill_inserted=1)},
        loss_mask_sidecar="mask", fim_ids=FIM_IDS, eos_id=EOS, **kw,
    )


def test_apply_fim_row_no_fim_skips_without_consuming_random_draws():
    row = _doc_row(40, 3)
    flags = np.zeros(40, dtype=bool)
    flags[20] = True
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    out = apply_fim_row(row, r1, fim_rate=1.0, fim_ids=FIM_IDS, eos_id=EOS, no_fim=flags)
    assert out is row
    assert r1.random() == r2.random(), "a skipped segment must not touch the random stream"
    flags[:] = False
    assert apply_fim_row(row, np.random.default_rng(5), fim_rate=1.0, fim_ids=FIM_IDS, eos_id=EOS, no_fim=flags) is not row


@pytest.mark.parametrize("doc_shuffle", [False, True])
def test_labels_are_minus_100_exactly_at_mask_zero_and_masked_docs_skip_fim(shards, doc_shuffle):
    saw_masked_doc = saw_fim = 0
    with _mask_loader(shards, 2, doc_shuffle=doc_shuffle) as ld:
        for _ in range(60):
            x, y, side = ld.next_batch("cpu")
            m = side["mask"]
            assert y is not x and y.dtype == x.dtype
            assert ((y == -100) == (m == 0)).all() and (y[m == 1] == x[m == 1]).all()
            inserted = np.isin(x.numpy(), FIM_IDS)
            assert (m.numpy()[inserted] == 1).all(), "inserted sentinels are supervised"
            assert np.array_equal(side["echo"].numpy()[~inserted], echo_of(x.numpy()[~inserted]))
            saw_fim += int(inserted.any())
            for row, mrow in zip(x.tolist(), m.tolist()):
                for a, b in _seg_bounds(row):
                    if 0 in mrow[a:b]:
                        saw_masked_doc += 1
                        assert not set(row[a:b]) & set(FIM_IDS), "a document with an unsupervised token is never FIM'd"
    assert saw_masked_doc > 0 and saw_fim > 0


def _seg_bounds(row: list[int]) -> list[tuple[int, int]]:
    cuts = [i for i, t in enumerate(row) if t == BOS]
    if not cuts or cuts[0] != 0:
        cuts.insert(0, 0)
    return list(zip(cuts, cuts[1:] + [len(row)]))


def test_loss_mask_resume_is_exact_and_without_mask_batches_match_baseline(shards):
    with _mask_loader(shards, 6) as full:
        want = [tuple(t.numpy().copy() if hasattr(t, "numpy") else t for t in full.next_batch("cpu")[:2]) for _ in range(40)]
    with _mask_loader(shards, 6) as a:
        for _ in range(11):
            a.next_batch("cpu")
        state = a.state_dict()
    assert state["loss_mask_sidecar"] == "mask"
    with _mask_loader(shards, 6) as b:
        b.load_state_dict(state)
        for k in range(11, 40):
            x, y, _ = b.next_batch("cpu")
            assert np.array_equal(x.numpy(), want[k][0]) and np.array_equal(y.numpy(), want[k][1])
    with PinnedShardLoader(shards, seq_len=SSEQ, batch_size=SBATCH, pin_memory=False, allow_epochs=True, fim_rate=0.5,
                           fim_ids=FIM_IDS, eos_id=EOS, loss_mask_sidecar=None,
                           sidecars={"echo": SidecarSpec(write_echo_sidecars(shards), fill_inserted=FILL_INS),
                                     "mask": SidecarSpec(write_mask_sidecars(shards), fill_inserted=1)}) as c:
        with pytest.raises(ValueError, match="loss_mask_sidecar mismatch"):
            c.load_state_dict(state)
    assert batch_hash(plain_batches(shards, 1, **GOLDEN_CONFIGS["doc_shuffle_fim"])) == GOLDEN["doc_shuffle_fim/1"]


def test_loss_mask_refusals(shards):
    side = {"echo": SidecarSpec(write_echo_sidecars(shards))}
    with pytest.raises(ValueError, match="names a sidecar that was not given"):
        PinnedShardLoader(shards, seq_len=SSEQ, batch_size=SBATCH, pin_memory=False, sidecars=side,
                          loss_mask_sidecar="mask")
    with pytest.raises(ValueError, match="names a sidecar that was not given"):
        PinnedShardLoader(shards, seq_len=SSEQ, batch_size=SBATCH, pin_memory=False, loss_mask_sidecar="mask")
    with pytest.raises(ValueError, match="loss-mask sidecar"):
        PinnedShardLoader(shards, seq_len=SSEQ, batch_size=SBATCH, pin_memory=False, sidecars=side,
                          manifest_kind="midtrain-structured")
    masks = {"mask": SidecarSpec(write_mask_sidecars(shards), fill_inserted=0)}
    with pytest.raises(ValueError, match="fill_inserted=1"):
        PinnedShardLoader(shards, seq_len=SSEQ, batch_size=SBATCH, pin_memory=False, sidecars=masks,
                          loss_mask_sidecar="mask", fim_rate=0.5)


# ---------------------------------------------------------------------------------------------------------------
# C5-PK: best-fit packing
# ---------------------------------------------------------------------------------------------------------------
PSEQ = 32  # shorter than the longest fixture documents (up to 59 tokens), so chunking is exercised
PAD = 3
FILL_PAD = 0x55


def _pk_loader(paths, seed=0, *, batch=2, allow_epochs=True, rank=0, world=1, mask=False, **kw) -> PinnedShardLoader:
    specs = {"echo": SidecarSpec(write_echo_sidecars(paths), fill_inserted=FILL_INS, fill_pad=FILL_PAD)}
    if mask:
        specs["mask"] = SidecarSpec(write_mask_sidecars(paths), fill_inserted=1, fill_pad=0)
        kw["loss_mask_sidecar"] = "mask"
    kw.setdefault("pack_buffer_docs", 7)
    return PinnedShardLoader(
        paths, seq_len=PSEQ, batch_size=batch, pin_memory=False, allow_epochs=allow_epochs, epoch_seed=seed,
        worker_rank=rank, world_size=world, sidecars=specs, pack_mode="best_fit", pad_id=PAD, bos_id=BOS,
        eos_id=EOS, fim_ids=FIM_IDS, **kw,
    )


def _drain_epoch(ld: PinnedShardLoader, max_batches: int = 100_000):
    xs, ys, es = [], [], []
    for _ in range(max_batches):  # bounded: an allow_epochs=True loader never raises EpochWrapError (F100)
        try:
            x, y, side = ld.next_batch("cpu")
        except EpochWrapError:
            return xs, ys, es
        xs.append(x.numpy().copy()); ys.append(y.numpy().copy()); es.append(side["echo"].numpy().copy())
    raise AssertionError(f"no EpochWrapError after {max_batches} batches; was the loader built with allow_epochs=False?")


from orrery.data_pipeline import EpochWrapError  # noqa: E402


@pytest.mark.parametrize("rank,world", [(0, 1), (1, 2)])
def test_pack_serves_every_document_token_exactly_once_per_epoch(shards, rank, world):
    with _pk_loader(shards, 3, batch=1, allow_epochs=False, rank=rank, world=world) as ld:
        xs, ys, es = _drain_epoch(ld)
        want = np.concatenate([np.fromfile(p, dtype="<u2") for p in shards])[ld.shard_start : ld.shard_end]
        assert ld.tokens_yielded == want.shape[0]
        state_after = ld.state_dict()
    x = np.concatenate(xs)  # (rows, PSEQ)
    y = np.concatenate(ys)
    e = np.concatenate(es)
    real = x != PAD
    assert x.shape[1] == PSEQ and (~real).any(), "rows are padded to seq_len and the fixture leaves some pad"
    assert np.array_equal(np.sort(x[real]), np.sort(want.astype(np.int64))), "each token exactly once"
    assert (y[~real] == -100).all() and (y[real] == x[real]).all()
    assert (e[~real] == FILL_PAD).all() and np.array_equal(e[real], echo_of(x[real]))
    # pads only at the tail of a row
    for row in real:
        assert not (row[1:] & ~row[:-1]).any()
    assert state_after["pack_buffer"] >= 1 and state_after["cursor"] == want.shape[0]


@pytest.mark.parametrize("seed", [0, 7])
def test_pack_continuation_chunks_only_head_a_row(shards, seed):
    """A chunk split off a long document has no <bos>; after another document it would join it in the document mask."""
    from orrery.data_pipeline import PinnedShardLoader as _L  # noqa: F401
    with _pk_loader(shards, seed, batch=1, allow_epochs=False) as ld:
        xs, _, _ = _drain_epoch(ld)
    x = np.concatenate(xs)
    n_cont = 0
    for row in x:
        real = row[row != PAD]
        n_cont += int(real[0] != BOS)
        # every document boundary after position 0 (token after an <eos>) is a <bos>
        after_eos = real[1:][real[:-1] == EOS]
        assert (after_eos == BOS).all(), row.tolist()
    assert n_cont > 0, "the fixture must exercise split documents (PSEQ is shorter than the longest document)"


@pytest.mark.parametrize("rank,world", [(0, 1), (1, 2), (0, 3), (1, 3), (2, 3), (1, 4), (3, 4)])
def test_pack_slice_head_fragment_never_follows_another_document(shards, rank, world):
    """With world_size > 1 a worker slice can start mid-document: that head fragment has no <bos>, so it must head its
    row like any continuation chunk; best-fit would otherwise put it after another document's <eos>, and the
    intra-document mask (doc id = running count of <bos>) would merge the two documents."""
    with _pk_loader(shards, 0, batch=1, allow_epochs=False, rank=rank, world=world, pack_buffer_docs=10_000) as ld:
        xs, _, _ = _drain_epoch(ld)
    x = np.concatenate(xs)
    for row in x:
        real = row[row != PAD]
        after_eos = real[1:][real[:-1] == EOS]
        assert (after_eos == BOS).all(), f"rank {rank}/{world}: non-<bos> unit after an <eos>: {row.tolist()}"
        doc_ids = np.cumsum(real == BOS)  # what the model's intra-document mask computes
        for d in np.unique(doc_ids):
            seg = real[doc_ids == d]
            eos_at = np.flatnonzero(seg == EOS)
            assert eos_at.size <= 1 and (eos_at.size == 0 or eos_at[0] == seg.size - 1), (rank, world, row.tolist())
            assert int((seg >= 1000).sum()) <= 1, f"one mask segment holds two document ids: {row.tolist()}"


def test_pack_pad_share_is_small_and_better_than_tiny_buffers(shards):
    def share(buffer_docs: int) -> float:
        with _pk_loader(shards, 1, batch=1, allow_epochs=False, pack_buffer_docs=buffer_docs) as ld:
            xs, _, _ = _drain_epoch(ld)
        x = np.concatenate(xs)
        return float((x == PAD).mean())

    big, tiny = share(10_000), share(1)
    assert big < tiny and big <= 0.10, (big, tiny)  # fixture only (continuation chunks head their own row, so tiny rows pad more): the v4-at-2048 bar (<= 2%) is a data-lane check


@pytest.mark.parametrize("fim_rate", [0.0, 0.5])
@pytest.mark.parametrize("mask", [False, True])
def test_pack_resume_is_identical_across_epochs_with_fim_and_mask(shards, fim_rate, mask):
    kw = dict(fim_rate=fim_rate, mask=mask)

    def grab(ld, n):
        out = []
        for _ in range(n):
            b = ld.next_batch("cpu")
            out.append(tuple(t.numpy().copy() for t in (b[0], b[1], b[2]["echo"])))
        return out

    with _pk_loader(shards, 8, **kw) as full:
        want = grab(full, 100)  # ~3 epochs of the tiny fixture
        assert full.epoch >= 2
    with _pk_loader(shards, 8, **kw) as a:
        got = grab(a, 40)
        state = a.state_dict()
    assert state["pack_mode"] == "best_fit" and "pack_row" in state
    with _pk_loader(shards, 8, **kw) as b:
        b.load_state_dict(state)
        got += grab(b, 60)
    for g, w in zip(got, want):
        for gi, wi in zip(g, w):
            assert np.array_equal(gi, wi)
    with _pk_loader(shards, 8, pack_buffer_docs=5, **kw) as c:
        with pytest.raises(ValueError, match="pack_buffer_docs mismatch"):
            c.load_state_dict(state)
    with PinnedShardLoader(shards, seq_len=PSEQ, batch_size=2, pin_memory=False, allow_epochs=True, epoch_seed=8,
                           fim_rate=fim_rate, fim_ids=FIM_IDS, eos_id=EOS,
                           sidecars={"echo": SidecarSpec(write_echo_sidecars(shards), fill_inserted=FILL_INS, fill_pad=FILL_PAD),
                                     **({"mask": SidecarSpec(write_mask_sidecars(shards), fill_inserted=1)} if mask else {})},
                           loss_mask_sidecar="mask" if mask else None) as plain:
        with pytest.raises(ValueError, match="pack_mode mismatch"):
            plain.load_state_dict(state)


def test_pack_fim_leaves_pads_and_row_length_alone(shards):
    n_fim = 0
    with _pk_loader(shards, 4, fim_rate=1.0) as ld:
        for _ in range(40):
            x, y, side = ld.next_batch("cpu")
            xs, es = x.numpy(), side["echo"].numpy()
            pad = (xs == PAD)
            assert (es[pad] == FILL_PAD).all() and (y.numpy()[pad] == -100).all()
            inserted = np.isin(xs, FIM_IDS)
            n_fim += int(inserted.any())
            assert (es[inserted] == FILL_INS).all()
            ok = ~pad & ~inserted
            assert np.array_equal(es[ok], echo_of(xs[ok]))
    assert n_fim > 0


def test_pack_wrap_error_leaves_state_unchanged_and_set_shape_guard(shards):
    with _pk_loader(shards, 2, batch=1, allow_epochs=False) as ld:
        _drain_epoch(ld)
        before = ld.state_dict()
        with pytest.raises(EpochWrapError):
            ld.next_batch("cpu")
        assert ld.state_dict() == before
        ld.set_shape(1, PSEQ)
        with pytest.raises(ValueError, match="set_shape may only change batch_size"):
            ld.set_shape(1, PSEQ // 2)
    with pytest.raises(ValueError, match="pack_mode"):
        PinnedShardLoader(shards, seq_len=PSEQ, batch_size=1, pin_memory=False, pack_mode="nope")


def test_concat_default_still_matches_baseline_after_pack(shards):
    assert batch_hash(plain_batches(shards, 2, **GOLDEN_CONFIGS["plain"])) == GOLDEN["plain/2"]
    assert batch_hash(plain_batches(shards, 0, **GOLDEN_CONFIGS["doc_shuffle"])) == GOLDEN["doc_shuffle/0"]


# ---------------------------------------------------------------------------------------------------------------
# Failure paths and contracts other lanes rely on (added by the test-author pass)
# ---------------------------------------------------------------------------------------------------------------
from orrery.data_pipeline import sidecar_specs_from_manifest  # noqa: E402


def test_sidecar_spec_validation(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"\x00")
    with pytest.raises(ValueError, match="at least one file"):
        SidecarSpec([])
    with pytest.raises(ValueError, match="sha256 has 2 entries for 1 files"):
        SidecarSpec([f], sha256=["0" * 64, "1" * 64])
    with pytest.raises(ValueError, match="dtype must be 'uint8'"):
        SidecarSpec([f], dtype="uint16")
    for name in ("fill_inserted", "fill_pad"):
        for bad in (-1, 256):
            with pytest.raises(ValueError, match=f"{name} must fit uint8"):
                SidecarSpec([f], **{name: bad})
    ok = SidecarSpec(f, fill_inserted=255, fill_pad=0)  # a bare path is accepted and normalised to a tuple
    assert ok.paths == (f.resolve(),) and ok.fill_inserted == 255


def test_sidecar_open_refusals(shards):
    side = write_echo_sidecars(shards)
    kw = dict(seq_len=SEQ, batch_size=BATCH, pin_memory=False)
    with pytest.raises(ValueError, match="not a hex digest"):
        PinnedShardLoader(shards, sidecars={"echo": SidecarSpec(side, sha256=["Z" * 64] * len(side))}, **kw)
    with pytest.raises(ValueError, match="not a hex digest"):
        PinnedShardLoader(shards, sidecars={"echo": SidecarSpec(side, sha256=["ab"] * len(side))}, **kw)
    missing = list(side)
    missing[1] = side[1].with_name("nope.bin")
    with pytest.raises(FileNotFoundError):
        PinnedShardLoader(shards, sidecars={"echo": SidecarSpec(missing)}, **kw)
    with pytest.raises(ValueError, match="non-empty strings"):
        PinnedShardLoader(shards, sidecars={"": SidecarSpec(side)}, **kw)
    with pytest.raises(TypeError, match="must be a SidecarSpec"):
        PinnedShardLoader(shards, sidecars={"echo": side}, **kw)


def test_sidecar_sha_is_recorded_and_changes_with_content(shards):
    side = write_echo_sidecars(shards)
    kw = dict(seq_len=SEQ, batch_size=BATCH, pin_memory=False)
    with PinnedShardLoader(shards, sidecars={"echo": SidecarSpec(side)}, **kw) as a:
        sha_a = dict(a.sidecar_sha256)
        assert a.sidecar_names == ("echo",) and a.state_dict()["sidecars"] == sha_a
    with PinnedShardLoader(shards, sidecars={"echo": SidecarSpec(side)}, **kw) as b:
        assert dict(b.sidecar_sha256) == sha_a, "the digest is deterministic"
    side[1].write_bytes(bytes([side[1].read_bytes()[0] ^ 1]) + side[1].read_bytes()[1:])
    with PinnedShardLoader(shards, sidecars={"echo": SidecarSpec(side)}, **kw) as c:
        assert dict(c.sidecar_sha256) != sha_a


def _manifest_for(shards: list[Path], side: list[Path], **fills) -> dict:
    return {
        "shards": {"train_shards": [{"filename": p.name} for p in shards]},
        "sidecars": {"echo": {"train_shards": [
            {"filename": q.name, "sha256": hashlib.sha256(q.read_bytes()).hexdigest()} for q in side], **fills}},
    }


def test_sidecar_specs_from_manifest_contract(shards):
    side = write_echo_sidecars(shards)
    m = _manifest_for(shards, side, fill_inserted=7, fill_pad=9)
    specs = sidecar_specs_from_manifest(m, shards[0].parent)
    assert set(specs) == {"echo"} and specs["echo"].fill_inserted == 7 and specs["echo"].fill_pad == 9
    assert specs["echo"].sha256 == tuple(r["sha256"] for r in m["sidecars"]["echo"]["train_shards"])
    with PinnedShardLoader(shards, seq_len=SEQ, batch_size=BATCH, pin_memory=False, sidecars=specs) as ld:
        x, y, s = ld.next_batch("cpu")
        assert np.array_equal(s["echo"].numpy(), echo_of(x.numpy()))
    assert sidecar_specs_from_manifest({"shards": m["shards"]}, shards[0].parent) == {}, "no table, no sidecars"
    short = _manifest_for(shards, side)
    short["sidecars"]["echo"]["train_shards"].pop()
    with pytest.raises(ValueError, match="lists 1 files for 2 train shards"):
        sidecar_specs_from_manifest(short, shards[0].parent)
    for evil in ("../x.bin", "sub/x.bin", "\\\\host\\share\\x.bin", "C:x.bin", ".."):
        bad = _manifest_for(shards, side)
        bad["sidecars"]["echo"]["train_shards"][0]["filename"] = evil
        with pytest.raises(Exception):
            sidecar_specs_from_manifest(bad, shards[0].parent)


def test_loader_constructor_argument_refusals(shards):
    kw = dict(seq_len=SSEQ, batch_size=SBATCH, pin_memory=False)
    with pytest.raises(ValueError, match="fim_mode"):
        PinnedShardLoader(shards, fim_mode="bogus", **kw)
    for bad in (-0.01, 1.01):
        with pytest.raises(ValueError, match="fim_ast_fraction"):
            PinnedShardLoader(shards, fim_ast_fraction=bad, **kw)
    with pytest.raises(ValueError, match="pack_buffer_docs"):
        PinnedShardLoader(shards, pack_mode="best_fit", pack_buffer_docs=0, **kw)
    with pytest.raises(ValueError, match="pad_id"):
        PinnedShardLoader(shards, pack_mode="best_fit", pad_id=70000, **kw)


def test_apply_fim_row_ast_argument_refusals():
    row = _doc_row(40, 1)
    marks = ast_marks_for(row)
    common = dict(fim_rate=1.0, fim_ids=FIM_IDS, eos_id=EOS, fim_mode="ast")
    with pytest.raises(ValueError, match="ast_marks"):
        apply_fim_row(row, np.random.default_rng(0), **common)
    with pytest.raises(ValueError, match="same length"):
        apply_fim_row(row, np.random.default_rng(0), ast_marks=marks[:-1], **common)
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="ast_fraction"):
            apply_fim_row(row, np.random.default_rng(0), ast_marks=marks, ast_fraction=bad, **common)
    with pytest.raises(ValueError, match="fim_mode"):
        apply_fim_row(row, np.random.default_rng(0), fim_rate=1.0, fim_ids=FIM_IDS, eos_id=EOS, fim_mode="x")


def test_ast_fraction_zero_never_uses_a_span_and_fraction_one_with_marks_does():
    zero, one = {}, {}
    for trial in range(60):
        row = _doc_row(48, trial)
        apply_fim_row(row, np.random.default_rng(trial), fim_rate=1.0, fim_ids=FIM_IDS, eos_id=EOS, fim_mode="ast",
                      ast_marks=ast_marks_for(row), ast_fraction=0.0, stats=zero)
        apply_fim_row(row, np.random.default_rng(trial), fim_rate=1.0, fim_ids=FIM_IDS, eos_id=EOS, fim_mode="ast",
                      ast_marks=ast_marks_for(row), ast_fraction=1.0, stats=one)
    assert zero.get("ast_attempts", 0) == 0, zero
    assert one.get("ast_attempts", 0) == 60 and one.get("ast_fallbacks", 0) == 0, one


def test_restore_refuses_changed_ast_and_pack_settings(shards):
    with _ast_loader(shards) as ld:
        ld.next_batch("cpu")
        state = ld.state_dict()
    with _ast_loader(shards, fim_ast_fraction=0.5) as other:
        with pytest.raises(ValueError, match="AST FIM setting mismatch"):
            other.load_state_dict(state)
    with _ast_loader(shards, fim_mode="random") as other:
        with pytest.raises(ValueError, match="fim_mode mismatch"):
            other.load_state_dict(state)
    with _pk_loader(shards, 0) as pk:
        pk.next_batch("cpu")
        pstate = pk.state_dict()
        assert pstate["pack_mode"] == "best_fit"
    with _pk_loader(shards, 0, pack_buffer_docs=9) as other:
        with pytest.raises(ValueError, match="pack_buffer_docs mismatch"):
            other.load_state_dict(pstate)
    with _sc_loader(shards) as concat:
        with pytest.raises(ValueError, match="pack_mode mismatch"):
            concat.load_state_dict(pstate)
    neg = dict(pstate, pack_row=-1)
    with _pk_loader(shards, 0) as pk2:
        with pytest.raises(ValueError, match="pack_buffer / pack_row must be >= 0"):
            pk2.load_state_dict(neg)


def test_pack_rows_are_exactly_seq_len_with_pad_only_at_row_tails_and_labels_match(shards):
    with _pk_loader(shards, 1, allow_epochs=False) as ld:
        xs, ys, es = _drain_epoch(ld)
    assert xs
    for x, y, e in zip(xs, ys, es):
        assert x.shape[1] == PSEQ
        for xr, yr, er in zip(x, y, e):
            pad = xr == PAD
            if pad.any():
                first = int(np.argmax(pad))
                assert pad[first:].all(), "padding sits only at the tail of a row"
                assert (er[pad] == FILL_PAD).all()
            assert (yr[pad] == -100).all() and (yr[~pad] == xr[~pad]).all()


# ---------------------------------------------------------------------------------------------------------------
# Review fixes: AST span length cap, sidecar checksum verification
# ---------------------------------------------------------------------------------------------------------------
def test_ast_span_cap_never_picks_a_longer_span_and_falls_back_when_all_are_too_long():
    row = np.concatenate([_doc_row(70, 3), np.array([BOS, 2000, 300], dtype=np.uint16)])  # fragment absorbs the +3
    marks = np.zeros(row.shape[0], dtype=np.uint8)
    marks[3] |= 1; marks[60] |= 1 << 3     # 58 tokens: nearly the whole body
    marks[5] |= 2; marks[8] |= 2 << 3      # 4 tokens
    pre, suf, mid = FIM_IDS
    stats: dict[str, int] = {}
    for trial in range(200):
        out = apply_fim_row(row, np.random.default_rng(trial), fim_rate=1.0, fim_spm_rate=0.0, fim_ids=FIM_IDS,
                            eos_id=EOS, fim_mode="ast", ast_fraction=1.0, ast_marks=marks, ast_max_span=10, stats=stats)
        o = out.tolist()
        middle = o[o.index(mid) + 1:]
        middle = middle[: middle.index(EOS)]
        assert len(middle) <= 10, "a span longer than the cap must never be the middle"
        assert len(middle) == 4
    assert stats.get("ast_fallbacks", 0) == 0
    big = set()
    for trial in range(200):
        out = apply_fim_row(row, np.random.default_rng(trial), fim_rate=1.0, fim_spm_rate=0.0, fim_ids=FIM_IDS,
                            eos_id=EOS, fim_mode="ast", ast_fraction=1.0, ast_marks=marks, ast_max_span=100)
        o = out.tolist()
        m_ = o[o.index(mid) + 1:]
        big.add(len(m_[: m_.index(EOS)]))
    assert big == {58, 4}, "with a roomy cap both spans are used"
    stats = {}
    apply_fim_row(row, np.random.default_rng(0), fim_rate=1.0, fim_ids=FIM_IDS, eos_id=EOS, fim_mode="ast",
                  ast_fraction=1.0, ast_marks=marks, ast_max_span=2, stats=stats)
    assert stats == {"ast_attempts": 1, "ast_fallbacks": 1}, "no span within the cap -> random fallback, counted"
    with pytest.raises(ValueError, match="ast_max_span"):
        apply_fim_row(row, np.random.default_rng(0), fim_rate=1.0, fim_ids=FIM_IDS, fim_mode="ast", ast_marks=marks, ast_max_span=0)


def test_loader_records_and_checks_the_ast_cap_on_resume(shards):
    side = write_ast_sidecars(shards)
    kw = dict(seq_len=SSEQ, batch_size=SBATCH, pin_memory=False, allow_epochs=True, bos_id=BOS, eos_id=EOS,
              fim_rate=1.0, fim_ids=FIM_IDS, fim_mode="ast", sidecars={"ast": SidecarSpec(side)})
    with PinnedShardLoader(shards, fim_ast_max_span=20, **kw) as a:
        a.next_batch("cpu")
        state = a.state_dict()
    assert state["fim_ast_max_span"] == 20
    with PinnedShardLoader(shards, fim_ast_max_span=20, **kw) as b:
        b.load_state_dict(state)
    with PinnedShardLoader(shards, fim_ast_max_span=21, **kw) as c:
        with pytest.raises(ValueError, match="AST FIM setting mismatch"):
            c.load_state_dict(state)
    with pytest.raises(ValueError, match="fim_ast_max_span"):
        PinnedShardLoader(shards, fim_ast_max_span=0, **kw)


def test_manifest_pinned_sidecar_byte_flip_refuses(shards):
    side = write_echo_sidecars(shards)
    m = _manifest_for(shards, side)
    base = shards[0].parent
    sidecar_specs_from_manifest(m, base)  # intact: accepted
    good = side[1].read_bytes()
    flipped = bytearray(good)
    flipped[0] ^= 1
    side[1].write_bytes(bytes(flipped))
    with pytest.raises(ValueError, match="manifest pins"):
        sidecar_specs_from_manifest(m, base)
    # a spec built straight from the pinned digests (not verified by a helper) is re-hashed when the loader opens
    pinned = SidecarSpec(side, sha256=[r["sha256"] for r in m["sidecars"]["echo"]["train_shards"]])
    with pytest.raises(ValueError, match="was pinned"):
        PinnedShardLoader(shards, seq_len=SEQ, batch_size=BATCH, pin_memory=False, sidecars={"echo": pinned})
    side[1].write_bytes(good)
    with PinnedShardLoader(shards, seq_len=SEQ, batch_size=BATCH, pin_memory=False, sidecars={"echo": pinned}) as ld:
        assert ld.sidecar_names == ("echo",)
