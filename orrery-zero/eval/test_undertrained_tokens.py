"""CPU fixture tests for undertrained_tokens (C5-U1): planted untrained rows land in the top-k."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parents[1])):
    if p not in sys.path:
        sys.path.insert(0, p)

import undertrained_tokens as U  # noqa: E402

VOCAB, DIM = 600, 64


def _fixture(seed=0):
    rng = np.random.default_rng(seed)
    emb = rng.normal(size=(VOCAB, DIM)).astype(np.float32)
    hist = rng.integers(10, 1000, size=VOCAB).astype(np.int64)
    planted = [22, 23, 30, 39, 77, 301, 455]
    shared = rng.normal(size=DIM).astype(np.float32) * 3
    for i in planted:
        emb[i] = shared + 0.1 * rng.normal(size=DIM).astype(np.float32)
        hist[i] = 0
    return emb, hist, planted


def test_planted_rows_rank_in_top_k():
    emb, hist, planted = _fixture()
    report = U.analyse(emb, hist, top_k=len(planted))
    assert report["never_trained_ids"] == sorted(planted)
    assert {r["id"] for r in report["top_k"]} == set(planted)
    assert report["top_k_never_trained_hits"] == len(planted)


def test_unplanted_trained_row_not_flagged():
    emb, hist, planted = _fixture()
    cos = U.cosine_to_untrained_mean(emb, U.never_trained_ids(hist))
    others = [i for i in range(VOCAB) if i not in planted]
    assert max(cos[others]) < min(cos[planted])


def test_nearest_ordinary_excludes_specials_and_finds_planted_neighbour():
    emb, hist, _ = _fixture()
    emb[400] = emb[18] * 2.0
    near = U.nearest_ordinary(emb, U.STRUCTURAL_IDS, k=3)
    assert set(near) == set(U.STRUCTURAL_IDS)
    assert all(i >= U.FIRST_ORDINARY_ID for rows in near.values() for i, _ in rows)
    assert near[18][0][0] == 400 and near[18][0][1] == pytest.approx(1.0)


def test_errors():
    emb, hist, _ = _fixture()
    with pytest.raises(ValueError):
        U.analyse(emb, hist[:-1])
    with pytest.raises(ValueError):
        U.analyse(emb, np.ones(VOCAB, dtype=np.int64))
    with pytest.raises(ValueError):
        U.cosine_to_untrained_mean(emb, np.array([VOCAB + 1]))


def test_cli_with_safetensors_checkpoint(tmp_path):
    st = pytest.importorskip("safetensors.numpy")
    emb, hist, planted = _fixture()
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    st.save_file({"model.embed_tokens.weight": emb}, str(ckpt / "model.safetensors"))
    np.save(tmp_path / "hist.npy", hist)
    out = tmp_path / "report.json"
    rc = U.main(["--checkpoint", str(ckpt), "--histogram", str(tmp_path / "hist.npy"), "--top-k", str(len(planted)),
                 "--out", str(out)])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["top_k_never_trained_hits"] == len(planted)


def test_fim_ids_excluded_only_when_fim_used():
    emb, hist, planted = _fixture()
    hist[[10, 11, 12]] = 0
    no_fim = U.analyse(emb, hist, top_k=5)
    assert {10, 11, 12} <= set(no_fim["never_trained_ids"])
    assert no_fim["fim_ids_treated_as_trained"] is False
    with_fim = U.analyse(emb, hist, top_k=5, fim_rate=0.5)
    assert not {10, 11, 12} & set(with_fim["never_trained_ids"])
    assert with_fim["never_trained_ids"] == sorted(planted)
    assert with_fim["fim_rate"] == 0.5 and with_fim["fim_ids_treated_as_trained"] is True


def test_cli_bf16_safetensors_and_fim_rate(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    emb, hist, planted = _fixture()
    hist[[10, 11, 12]] = 0
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    st.save_file({"model.embed_tokens.weight": torch.from_numpy(emb).to(torch.bfloat16)}, str(ckpt / "model.safetensors"))
    np.save(tmp_path / "hist.npy", hist)
    out = tmp_path / "report.json"
    rc = U.main(["--checkpoint", str(ckpt), "--histogram", str(tmp_path / "hist.npy"), "--top-k", str(len(planted)),
                 "--fim-rate", "0.5", "--out", str(out)])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["never_trained_ids"] == sorted(planted)
    assert report["top_k_never_trained_hits"] == len(planted)
