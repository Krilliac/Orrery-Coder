"""Regression tests for the API-audit findings of the data-pipeline lane (2026-12-06).

Finding ids: 26 (reused tokenizer gates), 27 (Hub revision lookup), 44/55 (FIM keeps ``<eos>`` after the middle),
45 (loader maps only its slice), 63 (legacy shuffled train.bin), 64 (finalize checks --data-files first),
105 (missing tokenizer sample source), 107 (trailing empty rows), 121 (resume binds the stream).
CPU only; synthetic data and tiny tokenizers; no network.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.data_pipeline as data_pipeline  # noqa: E402
from orrery.data_pipeline import PinnedShardLoader, apply_fim_row, prepare_shards, verify_manifest  # noqa: E402
from orrery.tests.test_finalize_exhausted import _exhausted_prep, corpus  # noqa: E402,F401  (corpus: fixture)
from orrery.tests.test_training_fixes import _FakeStreamingDataset, _legacy_tokenizer_dir, _prose_docs  # noqa: E402

BOS, EOS = 1, 2
FIM_IDS = (10, 11, 12)


# ---- FIM keeps <eos> after the middle (44, 55) ------------------------------------------------------------


def _doc(n: int, base: int = 100) -> np.ndarray:
    return np.arange(base, base + n, dtype=np.int64)


@pytest.mark.parametrize("spm_rate", [0.0, 1.0])
@pytest.mark.parametrize("seed", range(10))
def test_fim_moves_eos_after_the_middle(seed: int, spm_rate: float):
    seg = _doc(40)
    pad = _doc(12, 500)  # keeps the 3-token growth from truncating the first document
    row = np.concatenate([[BOS], seg, [EOS], [BOS], _doc(30, 300), [EOS], pad]).astype(np.int64)
    out = apply_fim_row(
        row, np.random.default_rng(seed), fim_rate=1.0, fim_spm_rate=spm_rate, fim_ids=FIM_IDS, bos_id=BOS, eos_id=EOS
    )
    pre, suf, mid = FIM_IDS
    i_mid = int(np.flatnonzero(out == mid)[0])
    first_eos = int(np.flatnonzero(out == EOS)[0])
    assert first_eos > i_mid, "<eos> must not appear before <mid>"
    # The middle is directly followed by <eos>, and the next token after that starts the next document.
    assert out[first_eos] == EOS and out[first_eos + 1] == BOS
    middle = out[i_mid + 1 : first_eos]
    if spm_rate == 1.0:
        # SPM: <pre> <suf> suffix <mid> prefix middle <eos>; ``middle`` here is prefix + middle
        assert out[1] == pre and out[2] == suf
        suffix = out[3:i_mid]
        assert np.array_equal(np.concatenate([middle, suffix]), seg)
    else:
        i_suf = int(np.flatnonzero(out == suf)[0])
        prefix = out[2:i_suf]  # out[0] is BOS, out[1] is <pre>
        suffix = out[i_suf + 1 : i_mid]
        assert np.array_equal(np.concatenate([prefix, middle, suffix]), seg)


def test_fim_eos_none_keeps_the_legacy_layout():
    seg = _doc(40)
    row = np.concatenate([[BOS], seg, [EOS], _doc(12, 500)]).astype(np.int64)
    out = apply_fim_row(row, np.random.default_rng(3), fim_rate=1.0, fim_ids=FIM_IDS, bos_id=BOS, eos_id=None)
    # Replay the draws: with eos_id=None the <eos> is an ordinary body token and the segment runs to the row end.
    body = row[1:]
    rng = np.random.default_rng(3)
    rng.random()
    a, b = sorted(int(x) for x in rng.integers(0, body.shape[0] + 1, size=2))
    spm = bool(rng.random() < 0.5)
    prefix, middle, suffix = body[:a], body[a:b], body[b:]
    pre, suf, mid = FIM_IDS
    parts = [[pre, suf], suffix, [mid], prefix, middle] if spm else [[pre], prefix, [suf], suffix, [mid], middle]
    expected = np.concatenate([[BOS], *parts]).astype(np.int64)
    n = row.shape[0]
    assert np.array_equal(out, expected[:n])


def test_fim_row_eos_property_over_random_packed_rows():
    """Per document: exactly one <eos>, directly after the middle, none before <mid> (guard from the audit)."""
    rng = np.random.default_rng(0)
    for trial in range(60):
        docs = []
        for _ in range(3):
            n = int(rng.integers(20, 50))
            docs.append(np.concatenate([[BOS], rng.integers(100, 900, size=n), [EOS]]))
        row = np.concatenate(docs).astype(np.int64)  # the last document loses its tail to the 3-token growth
        out = apply_fim_row(
            row, np.random.default_rng(trial), fim_rate=1.0, fim_spm_rate=0.5, fim_ids=FIM_IDS, bos_id=BOS, eos_id=EOS
        )
        starts = np.flatnonzero(out == BOS).tolist() + [out.shape[0]]
        for s, e in zip(starts[:-1], starts[1:]):
            seg = out[s:e]
            if EOS not in seg or FIM_IDS[2] not in seg:
                continue  # truncated at the row end
            i_mid = int(np.flatnonzero(seg == FIM_IDS[2])[0])
            eos_at = np.flatnonzero(seg == EOS).tolist()
            assert len(eos_at) == 1 and eos_at[0] > i_mid
            assert seg[-1] == EOS, "the middle is followed directly by <eos>, which ends the segment"


def test_loader_forwards_eos_id_to_the_fim_rewrite(tmp_path, monkeypatch):
    docs = [np.concatenate([[BOS], np.arange(100, 130), [EOS]]) for _ in range(8)]
    arr = np.concatenate(docs).astype(np.uint16)
    path = tmp_path / "t.bin"
    arr.tofile(path)
    seen: list[object] = []
    real = data_pipeline.apply_fim_row

    def spy(row, rng, **kw):
        seen.append(kw.get("eos_id"))
        return real(row, rng, **kw)

    monkeypatch.setattr(data_pipeline, "apply_fim_row", spy)
    with PinnedShardLoader(
        path, seq_len=32, batch_size=2, pin_memory=False, allow_epochs=True, fim_rate=1.0, eos_id=7
    ) as ld:
        ld.next_batch("cpu")
    assert seen and set(seen) == {7}
    with pytest.raises(ValueError, match="eos_id"):
        PinnedShardLoader(path, seq_len=32, batch_size=2, pin_memory=False, eos_id=70000)


# ---- loader maps only the shards of its slice (45) --------------------------------------------------------


def test_loader_maps_only_shards_overlapping_its_slice(tmp_path, monkeypatch):
    paths = []
    for i in range(6):
        p = tmp_path / f"s{i}.bin"
        np.full(64, i + 1, dtype=np.uint16).tofile(p)
        paths.append(p)
    opened: list[str] = []
    real = np.memmap

    def counting(path, *a, **k):
        opened.append(Path(path).name)
        return real(path, *a, **k)

    monkeypatch.setattr(np, "memmap", counting)
    with PinnedShardLoader(
        paths, seq_len=16, batch_size=2, worker_rank=2, world_size=3, pin_memory=False, allow_epochs=True
    ) as ld:
        # 384 tokens over 3 workers: rank 2 owns [256, 384) = shards 4 and 5 only.
        assert sorted(opened) == ["s4.bin", "s5.bin"]
        x, _ = ld.next_batch("cpu")
        assert set(x.flatten().tolist()) <= {5, 6}
        assert ld._mmaps is not None and [m is None for m in ld._mmaps] == [True, True, True, True, False, False]
    assert ld._mmaps is None


def test_loader_doc_shuffle_ignores_unmapped_shards(tmp_path):
    paths = []
    for i in range(4):
        p = tmp_path / f"d{i}.bin"
        docs = [np.concatenate([[BOS], np.full(15, 100 + i * 10 + j)]) for j in range(4)]
        np.concatenate(docs).astype(np.uint16).tofile(p)
        paths.append(p)
    with PinnedShardLoader(
        paths, seq_len=16, batch_size=2, worker_rank=1, world_size=2, pin_memory=False, doc_shuffle=True,
        allow_epochs=True, bos_id=BOS,
    ) as ld:
        x, _ = ld.next_batch("cpu")
        assert x.shape == (2, 16)
        assert int(x.max()) >= 120  # tokens come from shards 2 and 3 only (values 120..143)
        assert int(x[x != BOS].min()) >= 120


# ---- legacy single train.bin + shuffle (63) ---------------------------------------------------------------


def test_legacy_single_bin_with_shuffle_refuses_a_set_that_cannot_fit_in_memory(tmp_path):
    with pytest.raises(ValueError, match="buffers the whole train set in memory"):
        prepare_shards(
            out_dir=tmp_path / "o", tokenizer_dir=tmp_path / "unused", train_tokens=data_pipeline.LEGACY_SHUFFLE_MAX_TOKENS + 1,
            shard_tokens=None, shuffle_seed=1337, dataset_iter=[],
        )


# ---- finalize checks --data-files before hashing anything (64) --------------------------------------------


def test_finalize_without_data_files_refuses_before_hashing(corpus, monkeypatch):
    out, _tok, _manifest = _exhausted_prep(corpus)

    def hashed(*a, **k):
        raise AssertionError("verify_manifest hashed the shards before the --data-files check")

    monkeypatch.setattr(data_pipeline, "verify_manifest", hashed)
    with pytest.raises(ValueError, match="--data-files is required"):
        data_pipeline.finalize_exhausted_prep(out, None, progress=None)


# ---- Hub revision lookup (27) and resume binding (121) ----------------------------------------------------


class _Info:
    def __init__(self, sha: str) -> None:
        self.sha = sha


def test_resolve_dataset_revision_retries_then_succeeds(monkeypatch):
    import huggingface_hub

    calls = {"n": 0}

    class FlakyApi:
        def dataset_info(self, name):
            calls["n"] += 1
            if calls["n"] < 3:
                raise ConnectionError("blip")
            return _Info("deadbeef")

    monkeypatch.setattr(huggingface_hub, "HfApi", FlakyApi)
    monkeypatch.setattr(data_pipeline.time, "sleep", lambda s: None)
    assert data_pipeline._resolve_dataset_revision("d/x", None) == "deadbeef"
    assert calls["n"] == 3


def test_resolve_dataset_revision_warns_loudly_when_unpinned(monkeypatch, capsys):
    import huggingface_hub

    class DeadApi:
        def dataset_info(self, name):
            raise ConnectionError("down")

    monkeypatch.setattr(huggingface_hub, "HfApi", DeadApi)
    monkeypatch.setattr(data_pipeline.time, "sleep", lambda s: None)
    assert data_pipeline._resolve_dataset_revision("d/x", None) is None
    err = capsys.readouterr().err
    assert "UNPINNED" in err and "d/x" in err


def _hub_kwargs(tmp_path, docs):
    return dict(
        tokenizer_dir=_legacy_tokenizer_dir(tmp_path, docs),
        dataset="synthetic/hub",
        config="v1",
        skip_tokenizer_docs=0,
        val_docs=10,
        shard_tokens=2000,
        shuffle_seed=None,
    )


def test_resume_reuses_the_recorded_revision_without_asking_the_hub(tmp_path, monkeypatch):
    import datasets
    import huggingface_hub

    docs = _prose_docs(400)
    seen: list[object] = []

    def fake_load(*a, **k):
        seen.append(k.get("revision"))
        return _FakeStreamingDataset(docs)

    monkeypatch.setattr(datasets, "load_dataset", fake_load)
    kwargs = _hub_kwargs(tmp_path, docs)
    out = tmp_path / "hub"
    first = prepare_shards(out_dir=out, train_tokens=3000, dataset_revision="rev-one", **kwargs)
    assert first["dataset_revision"] == "rev-one"

    class ExplodingApi:
        def dataset_info(self, name):
            raise AssertionError("resume must not look the revision up again")

    class MovedApi:  # the Hub's head moved on since the first run
        def dataset_info(self, name):
            return _Info("rev-two")

    monkeypatch.setattr(huggingface_hub, "HfApi", MovedApi)
    second = prepare_shards(out_dir=out, train_tokens=6000, resume=True, **kwargs)
    assert second["dataset_revision"] == "rev-one" and seen[-1] == "rev-one"
    monkeypatch.setattr(huggingface_hub, "HfApi", ExplodingApi)
    third = prepare_shards(out_dir=out, train_tokens=8000, resume=True, **kwargs)
    assert third["dataset_revision"] == "rev-one" and seen[-1] == "rev-one"


def test_resume_of_an_unpinned_hub_prep_is_refused(tmp_path, monkeypatch):
    import datasets
    import huggingface_hub

    docs = _prose_docs(400)
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: _FakeStreamingDataset(docs))

    class DeadApi:
        def dataset_info(self, name):
            raise ConnectionError("down")

    monkeypatch.setattr(huggingface_hub, "HfApi", DeadApi)
    monkeypatch.setattr(data_pipeline.time, "sleep", lambda s: None)
    kwargs = _hub_kwargs(tmp_path, docs)
    out = tmp_path / "hub"
    first = prepare_shards(out_dir=out, train_tokens=3000, **kwargs)
    assert first["dataset_revision"] is None

    class BackApi:
        def dataset_info(self, name):
            return _Info("rev-late")

    monkeypatch.setattr(huggingface_hub, "HfApi", BackApi)
    with pytest.raises(ValueError, match="without a pinned dataset_revision"):
        prepare_shards(out_dir=out, train_tokens=6000, resume=True, **kwargs)


# ---- trailing empty rows after a full shard (107) ---------------------------------------------------------


def test_trailing_empty_rows_after_a_full_shard_stay_covered(tmp_path):
    docs = _prose_docs(12) + [{"text": ""} for _ in range(5)]
    tok_dir = _legacy_tokenizer_dir(tmp_path, docs)
    out = tmp_path / "o"
    with pytest.raises(ValueError, match="Dataset exhausted after"):
        # shard_tokens=1: every non-empty document closes its own shard, so the 5 empty rows start a new one.
        prepare_shards(
            out_dir=out, tokenizer_dir=tok_dir, dataset="synthetic/x", config="v1", skip_tokenizer_docs=0,
            val_docs=2, train_tokens=10_000_000, dataset_iter=docs, shard_tokens=1,
        )
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    shards = manifest["shards"]["train_shards"]
    assert manifest["complete"] is False
    assert shards[-1]["doc_range"][1] == len(docs), "the empty tail must be inside the last shard's range"
    assert sum(s["raw_docs"] for s in shards) == len(docs) - 2
    assert manifest["doc_ranges"]["train"][1] == len(docs)
    assert not list(out.glob("*.tmp"))
    verify_manifest(out / "manifest.json", allow_incomplete=True)
    for s in shards:
        assert data_pipeline.compute_file_sha256(out / s["filename"]) == s["sha256"]


# ---- tokenizer: reused tokenizer gates (26) and missing sample source (105) ------------------------------


def _tiny_code_tokenizer(out_dir: Path):
    from orrery import code_tokenizer as ct

    texts = [f"def f_{i}(x):\n    return x + {i}\n" for i in range(300)] * 3
    return ct.train_code_tokenizer(out_dir, texts, vocab_size=400, min_frequency=1)


def test_verify_tokenizer_compat_accepts_a_trained_tokenizer(tmp_path):
    from orrery import code_tokenizer as ct

    fast = _tiny_code_tokenizer(tmp_path / "tok")
    ct._verify_tokenizer_compat(fast, ct.build_special_tokens(ct.CODE_NUM_SPECIAL_TOKENS))


def _swap_bos_eos_ids(tok_dir: Path) -> None:
    path = tok_dir / "tokenizer.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    vocab["<bos>"], vocab["<eos>"] = vocab["<eos>"], vocab["<bos>"]
    for entry in data["added_tokens"]:
        if entry["content"] == "<bos>":
            entry["id"] = vocab["<bos>"]
        elif entry["content"] == "<eos>":
            entry["id"] = vocab["<eos>"]
    data["added_tokens"].sort(key=lambda e: e["id"])
    path.write_text(json.dumps(data), encoding="utf-8")


def test_reuse_existing_runs_the_special_token_gate(tmp_path):
    from orrery import code_tokenizer as ct

    out = tmp_path / "tok"
    _tiny_code_tokenizer(out)
    _swap_bos_eos_ids(out)
    with pytest.raises(RuntimeError, match=r"Special token|legacy_tokenizer_problems|byte symbols"):
        ct.build_and_verify_tokenizer(
            repo_root=tmp_path, out_dir=out, manifest_out=tmp_path / "m.json",
            release_004_train=tmp_path / "none.jsonl", release_004_dev=tmp_path / "none-dev.jsonl",
            cpt_v2_train=tmp_path / "none2.jsonl", reuse_existing=True,
        )
    assert not (tmp_path / "m.json").exists()


def test_missing_cpt_v2_source_is_recorded_and_warned(tmp_path):
    from orrery.code_tokenizer import collect_balanced_code_sample

    train = tmp_path / "release.jsonl"
    rows = [{"id": f"r{i}.py", "source": "lib", "split": "train", "text": f"def f{i}():\n    return {i}\n"} for i in range(5)]
    train.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    missing = tmp_path / "cpt-v2" / "train_documents.jsonl"
    with pytest.warns(UserWarning, match="missing"):
        _, report = collect_balanced_code_sample(release_004_train=train, cpt_v2_train=missing, target_bytes=10_000)
    assert report.missing_sources == [str(missing)]
    _, ok = collect_balanced_code_sample(release_004_train=train, cpt_v2_train=train, target_bytes=10_000)
    assert ok.missing_sources == []


def test_verify_round_trip_still_raises_on_a_lossy_tokenizer(tmp_path):
    """Finding 11 relies on this contract: a lossy tokenizer raises instead of returning a failed count."""
    from orrery import code_tokenizer as ct

    class Lossy:
        def encode(self, text, add_special_tokens=False):
            return [0]

        def decode(self, ids, skip_special_tokens=False):
            return "x"

    with pytest.raises(RuntimeError, match="Round-trip failed"):
        ct.verify_round_trip(Lossy(), ["abc"], num_cases=20)
