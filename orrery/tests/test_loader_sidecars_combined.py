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
