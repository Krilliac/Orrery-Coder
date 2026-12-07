"""Offline tests for the v5 per-family shard writer (tiny in-process tokenizers, real verify_manifest and PinnedShardLoader)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from v5 import shard_writer as sw  # noqa: E402
from orrery import formats  # noqa: E402
from orrery.document_prompts import encode_literal_batch, resolve_doc_start  # noqa: E402
from orrery.data_pipeline import PinnedShardLoader, resolve_manifest_tokenizer_dir, compute_tokenizer_sha256, verify_manifest  # noqa: E402
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir  # noqa: E402

GATE = "b" * 64
SOURCES = [{"name": "toy", "dataset_id": "org/toy", "revision": "a" * 40, "licence": None, "licence_field": "lic",
            "licence_url": None, "attribution_text": ""}]
FIXED = {"name": "fixed", "dataset_id": "org/fixed", "revision": "c" * 40, "licence": "cc0-1.0",
         "licence_url": "https://example.org/cc0", "attribution_text": "Fixed data, CC0."}


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch):
    """The writer refuses to run below a 20 GiB free-disk floor (default); these tests are about the data, not the disk."""
    monkeypatch.setattr(sw, "_free_bytes", lambda _p: 1 << 50)


@pytest.fixture(scope="module")
def no_sep_tok():
    from transformers import PreTrainedTokenizerFast

    d = tiny_tokenizer_dir()
    return d, PreTrainedTokenizerFast.from_pretrained(str(d), local_files_only=True)


@pytest.fixture(scope="module")
def sep_tok(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tok_sep")
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=600, min_frequency=2, special_tokens=list(formats.SPECIAL_TOKENS),
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator([f"def f{i}(x):\n    return x + {i}\n" for i in range(200)], trainer=trainer)
    tok.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B", special_tokens=[])
    tok.save(str(d / "tokenizer.json"))
    PreTrainedTokenizerFast(tokenizer_file=str(d / "tokenizer.json"), bos_token="<bos>", eos_token="<eos>",
                            pad_token="<pad>", unk_token="<unk>", clean_up_tokenization_spaces=False).save_pretrained(d)
    return d, PreTrainedTokenizerFast.from_pretrained(str(d), local_files_only=True)


def _docs(family: str, n: int, licences=("cc0-1.0", "mit", "cc-by-4.0")):
    out = []
    for i in range(n):
        out.append({"doc_id": f"toy/{i}", "text": f"Document number {i}: the quick brown fox {i * 7} jumps.\n" * (1 + i % 4),
                    "source_id": "toy", "licence": licences[i % len(licences)], "url": f"https://example.org/{i}" if i % 2 else None,
                    "family": family, "provenance": "human", "upstream_file": "data/0.parquet", "path": f"pkg/mod{i}.py"})
    return out


def _write(family_dir, tok_dir, tok, family, docs, **kw):
    kw.setdefault("sources", SOURCES)
    kw.setdefault("shard_tokens", 400)
    kw.setdefault("val_frac", 0.2)
    with sw.FamilyShardWriter(family_dir, tok, tok_dir, family, gate_config_sha256=GATE, **kw) as w:
        bodies = sw.encode_bodies(tok, family, [(d["path"] if family == "code" else None, d["text"]) for d in docs])
        for b, d in zip(bodies, docs):
            w.add_document(b, d)
        return w.close()


def _read_shard(gen: Path, name: str) -> np.ndarray:
    return np.fromfile(gen / name, dtype="<u2")


def test_round_trip_real_loader(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    man = _write(tmp_path / "fam", tok_dir, tok, "wiki", _docs("wiki", 60))
    gen = sw.current_generation(tmp_path / "fam")
    assert gen.name == man["_generation"] and gen.parent.name == "generations"
    verified = verify_manifest(gen, tokenizer_dir=tok_dir)
    assert verified["format_version"] == 2 and verified["family"] == "wiki"
    assert verified["tokenizer_json_sha256"] == compute_tokenizer_sha256(tok_dir)
    assert verified["gate_config_sha256"] == GATE and verified["sources"] == SOURCES
    shards = [s["filename"] for s in verified["shards"]["train_shards"]]
    assert len(shards) > 1 and all(s["num_tokens"] >= 1 for s in verified["shards"]["train_shards"])
    assert all(len(s["sha256"]) == 64 for s in verified["shards"]["train_shards"])
    assert verified["total_tokens"] == verified["token_counts"]["train"] + verified["token_counts"]["val"]
    assert verified["total_documents"] == 60
    paths = [gen / s for s in shards]
    expect = np.concatenate([_read_shard(gen, s) for s in shards])
    known = [s["sha256"] for s in verified["shards"]["train_shards"]]
    with PinnedShardLoader(paths, seq_len=8, batch_size=2, pin_memory=False, allow_epochs=True, known_sha256=known) as ld:
        x = ld.next_batch("cpu")[0].numpy().reshape(-1)
        assert ld.shard_len == expect.size
        assert np.array_equal(x, expect[: x.size].astype(x.dtype))
    with PinnedShardLoader(gen / verified["shards"]["val"]["filename"], seq_len=4, batch_size=1, pin_memory=False,
                           allow_epochs=True) as vl:
        assert vl.shard_len == verified["token_counts"]["val"]


def test_doc_meta_matches_tokens_exactly(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    docs = _docs("qa", 50)
    by_id = {d["doc_id"]: d for d in docs}
    _write(tmp_path / "fam", tok_dir, tok, "qa", docs)
    gen = sw.current_generation(tmp_path / "fam")
    man = json.loads((gen / "manifest.json").read_text())
    eos = tok.convert_tokens_to_ids(formats.EOS)
    sep = tok.get_vocab()[formats.FILE_SEP]
    seen = 0
    for info in [man["shards"]["val"], *man["shards"]["train_shards"]]:
        tokens = _read_shard(gen, info["filename"])
        meta = pq.read_table(gen / info["doc_meta"]["filename"]).to_pylist()
        assert info["doc_meta"]["rows"] == len(meta) == info["raw_docs"]
        assert info["doc_meta"]["sha256"] == hashlib.sha256((gen / info["doc_meta"]["filename"]).read_bytes()).hexdigest()
        pos = 0
        for row in meta:
            d = by_id[row["id"]]
            assert row["token_offset"] == pos and row["shard"] == info["filename"]
            seg = tokens[pos: pos + row["token_length"]]
            assert seg[0] == sep and seg[-1] == eos
            assert seg[1:-1].tolist() == encode_literal_batch(tok, [d["text"]])[0]  # independent of the writer's own encoder
            assert row["text_sha256"] == hashlib.sha256(d["text"].encode()).hexdigest()
            assert (row["source"], row["licence"], row["family"], row["url"]) == (d["source_id"], d["licence"], "qa", d["url"])
            pos += row["token_length"]
            seen += 1
        assert pos == tokens.size
    assert seen == 50
    ids = [r["doc_index"] for r in pq.read_table(gen / man["shards"]["val"]["doc_meta"]["filename"]).to_pylist()]
    assert ids == list(range(len(ids)))


def test_code_framing_matches_v4_encoder(sep_tok, tmp_path):
    import build_multilang_shards as bms

    tok_dir, tok = sep_tok
    docs = _docs("code", 30)
    _write(tmp_path / "fam", tok_dir, tok, "code", docs)
    gen = sw.current_generation(tmp_path / "fam")
    man = json.loads((gen / "manifest.json").read_text())
    sep = tok.get_vocab()[formats.FILE_SEP]
    assert man["file_sep_encoding"] == "special-token-id" and man["file_sep_token_id"] == sep
    by_id = {d["doc_id"]: d for d in docs}
    for info in [man["shards"]["val"], *man["shards"]["train_shards"]]:
        tokens = _read_shard(gen, info["filename"])
        for row in pq.read_table(gen / info["doc_meta"]["filename"]).to_pylist():
            d = by_id[row["id"]]
            want = bms.encode_documents(tok, [(d["path"], d["text"])], sep)[0]
            assert tokens[row["token_offset"]: row["token_offset"] + row["token_length"]].tolist() == want.tolist()
            assert want[0] == sep and want[-1] == tok.convert_tokens_to_ids(formats.EOS)
    verify_manifest(gen, tokenizer_dir=tok_dir)


def test_tokenizer_without_file_sep_is_refused(no_sep_tok, tmp_path):
    tok_dir, tok = no_sep_tok
    assert tok.get_vocab().get(formats.FILE_SEP) is None
    for fam in ("code", "wiki"):
        with pytest.raises(sw.ShardWriterError, match="file_sep"):
            sw.FamilyShardWriter(tmp_path / fam, tok, tok_dir, fam, sources=SOURCES, gate_config_sha256=GATE)


def test_prose_family_is_framed_with_file_sep(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    _write(tmp_path / "fam", tok_dir, tok, "books_pd", _docs("books_pd", 20))
    gen = sw.current_generation(tmp_path / "fam")
    man = json.loads((gen / "manifest.json").read_text())
    sep = tok.get_vocab()[formats.FILE_SEP]
    assert man["file_sep_token_id"] == sep and man["document_format"].startswith(formats.FILE_SEP)
    assert resolve_doc_start(man, tok) == (sep, "file_sep")
    for info in [man["shards"]["val"], *man["shards"]["train_shards"]]:
        tokens = _read_shard(gen, info["filename"])
        starts = np.flatnonzero(tokens == sep)
        assert starts.tolist() == [r["token_offset"] for r in pq.read_table(gen / info["doc_meta"]["filename"]).to_pylist()]


def test_prose_family_loads_with_doc_shuffle_and_best_fit_pack(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    _write(tmp_path / "fam", tok_dir, tok, "wiki", _docs("wiki", 80))
    gen = sw.current_generation(tmp_path / "fam")
    man = verify_manifest(gen, tokenizer_dir=tok_dir)
    sep, why = resolve_doc_start(man, tok)
    assert (sep, why) == (tok.get_vocab()[formats.FILE_SEP], "file_sep")
    paths = [gen / s["filename"] for s in man["shards"]["train_shards"]]
    with PinnedShardLoader(paths, seq_len=16, batch_size=2, pin_memory=False, allow_epochs=True, doc_shuffle=True,
                           bos_id=sep, epoch_seed=3) as ld:
        assert ld._doc_starts is not None and ld._doc_starts.shape[0] == man["doc_counts"]["train_raw_docs"]
        ld.next_batch("cpu")
    with PinnedShardLoader(paths, seq_len=16, batch_size=2, pin_memory=False, allow_epochs=True, pack_mode="best_fit",
                           bos_id=sep, pad_id=tok.pad_token_id, epoch_seed=3) as ld:
        x = ld.next_batch("cpu")[0]
        assert x.shape == (2, 16)


def test_tokenizer_dir_is_manifest_relative(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    _write(tmp_path / "fam", tok_dir, tok, "wiki", _docs("wiki", 30))
    gen = sw.current_generation(tmp_path / "fam")
    man = json.loads((gen / "manifest.json").read_text())
    assert not Path(man["tokenizer_dir"]).is_absolute()
    assert (resolve_manifest_tokenizer_dir(man["tokenizer_dir"], gen / "manifest.json") / "tokenizer.json").is_file()


def test_uint16_overflow_is_a_hard_error(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    rec = _docs("wiki", 1)[0]
    w = sw.FamilyShardWriter(tmp_path / "fam", tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE)
    with pytest.raises(sw.TokenOverflowError, match="uint16"):
        w.add_document([50, 70000, 60], rec)
    with pytest.raises(sw.TokenOverflowError):
        w.add_document([-1], rec)
    with pytest.raises(sw.TokenOverflowError, match="vocabulary"):
        w.add_document([len(tok)], rec)
    w.abort()
    assert not (tmp_path / "fam" / sw.POINTER_NAME).exists()
    assert list((tmp_path / "fam").glob(".staging-*")) == []


def test_bad_inputs_are_refused(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    rec = _docs("wiki", 1)[0]
    with pytest.raises(sw.ShardWriterError, match="gate_config"):
        sw.FamilyShardWriter(tmp_path / "a", tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256="xyz")
    with pytest.raises(sw.ShardWriterError, match="unknown family"):
        sw.FamilyShardWriter(tmp_path / "b", tok, tok_dir, "nope", sources=SOURCES, gate_config_sha256=GATE)
    with sw.FamilyShardWriter(tmp_path / "c", tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE) as w:
        with pytest.raises(sw.ShardWriterError, match="family"):
            w.add_document([50], {**rec, "family": "qa"})
        with pytest.raises(sw.ShardWriterError, match="non-empty"):
            w.add_document([], rec)
        w.add_document([50, 60], rec)
        w.add_document([50, 60], rec)  # same doc_id twice
        with pytest.raises(sw.ShardWriterError, match="duplicate"):
            w.close()
    assert not (tmp_path / "c" / sw.POINTER_NAME).exists()


def test_crash_mid_write_keeps_previous_generation(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    first = sw.current_generation(fam)
    before = (fam / sw.POINTER_NAME).read_bytes()
    calls = {"n": 0}
    real = sw._finish_doc_meta

    def boom(path):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("injected crash while writing a shard sidecar")
        real(path)

    monkeypatch.setattr(sw, "_finish_doc_meta", boom)
    with pytest.raises(OSError, match="injected"):
        _write(fam, tok_dir, tok, "wiki", _docs("wiki", 80))
    assert (fam / sw.POINTER_NAME).read_bytes() == before and sw.current_generation(fam) == first
    verify_manifest(first, tokenizer_dir=tok_dir)
    assert [p.name for p in (fam / "generations").iterdir()] == [first.name]
    assert list(fam.glob(".staging-*")) == []


def test_crash_between_rename_and_pointer_swap(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    first = sw.current_generation(fam)

    def boom(*a, **k):
        raise OSError("injected crash before the pointer swap")

    monkeypatch.setattr(sw, "_write_pointer", boom)
    with pytest.raises(sw.ShardWriterError, match="publish_generation"):
        _write(fam, tok_dir, tok, "wiki", _docs("wiki", 80))
    assert sw.current_generation(fam) == first
    verify_manifest(first, tokenizer_dir=tok_dir)
    for g in (fam / "generations").iterdir():  # an unreferenced generation is complete, never half-written
        verify_manifest(g, tokenizer_dir=tok_dir)


def test_killed_writer_leaves_only_stale_staging(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    first = sw.current_generation(fam)
    w = sw.FamilyShardWriter(fam, tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE, shard_tokens=100)
    for d in _docs("wiki", 30):
        w.add_document(sw.encode_bodies(tok, "wiki", [(None, d["text"])])[0], d)
    # no close(): simulate SIGKILL
    assert sw.current_generation(fam) == first
    verify_manifest(first, tokenizer_dir=tok_dir)
    assert len(list(fam.glob(".staging-*"))) == 1
    w.abort()
    (fam / ".staging-deadbeef").mkdir()
    assert sw.remove_stale_staging(fam) == [".staging-deadbeef"]


def test_second_generation_swaps_pointer(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    first = sw.current_generation(fam)
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 80))
    second = sw.current_generation(fam)
    assert second != first and first.is_dir()
    verify_manifest(first, tokenizer_dir=tok_dir)
    verify_manifest(second, tokenizer_dir=tok_dir)


def _shard_bytes(fam):
    gen = sw.current_generation(fam)
    man = json.loads((gen / "manifest.json").read_text())
    return gen.name, [(_read_shard(gen, s["filename"])).tobytes() for s in [man["shards"]["val"], *man["shards"]["train_shards"]]]


def test_shuffle_is_deterministic_and_seed_dependent(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    docs = _docs("wiki", 70)
    _write(tmp_path / "a", tok_dir, tok, "wiki", docs, shuffle_buffer=16, seed=5)
    _write(tmp_path / "b", tok_dir, tok, "wiki", docs, shuffle_buffer=16, seed=5)
    _write(tmp_path / "c", tok_dir, tok, "wiki", docs, shuffle_buffer=16, seed=6)
    _write(tmp_path / "d", tok_dir, tok, "wiki", docs, shuffle_buffer=0, seed=5)
    na, a = _shard_bytes(tmp_path / "a")
    nb, b = _shard_bytes(tmp_path / "b")
    _, c = _shard_bytes(tmp_path / "c")
    _, d = _shard_bytes(tmp_path / "d")
    assert a == b and na == nb
    assert a != c and a != d
    order = lambda fam: [r["id"] for r in sw.find_documents(fam, ids=[x["doc_id"] for x in docs])]  # noqa: E731
    assert sorted(order(tmp_path / "a")) == sorted(order(tmp_path / "d"))
    assert order(tmp_path / "a") != order(tmp_path / "d")


def test_licence_counts_and_takedown_lookup(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    docs = _docs("papers", 45, licences=("cc0-1.0", "mit", "cc-by-4.0"))
    _write(tmp_path / "fam", tok_dir, tok, "papers", docs)
    gen = sw.current_generation(tmp_path / "fam")
    man = json.loads((gen / "manifest.json").read_text())
    lic = man["licence_counts"]
    assert set(lic) == {"cc0-1.0", "mit", "cc-by-4.0"}
    assert {k: v["docs"] for k, v in lic.items()} == {k: sum(1 for d in docs if d["licence"] == k) for k in lic}
    meta_tokens: dict[str, int] = {}
    for info in [man["shards"]["val"], *man["shards"]["train_shards"]]:
        for r in pq.read_table(gen / info["doc_meta"]["filename"]).to_pylist():
            meta_tokens[r["licence"]] = meta_tokens.get(r["licence"], 0) + r["token_length"]
    assert {k: v["tokens"] for k, v in lic.items()} == meta_tokens
    assert sum(v["tokens"] for v in lic.values()) == man["total_tokens"]
    assert sum(v["docs"] for v in lic.values()) == man["total_documents"] == 45
    by_lic = sw.find_documents(tmp_path / "fam", licences=["mit"])
    assert {r["id"] for r in by_lic} == {d["doc_id"] for d in docs if d["licence"] == "mit"}
    by_id = sw.find_documents(tmp_path / "fam", ids=["toy/3", "toy/4", "toy/missing"])
    assert {r["id"] for r in by_id} == {"toy/3", "toy/4"}
    assert sw.find_documents(tmp_path / "fam") == []
    row = by_id[0]
    assert {"shard", "token_offset", "token_length", "doc_index", "split"} <= set(row)


def test_empty_validation_is_refused(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    with pytest.raises(sw.ShardWriterError, match="validation"):
        _write(tmp_path / "fam", tok_dir, tok, "wiki", _docs("wiki", 3), val_frac=1e-9)
    assert not (tmp_path / "fam" / sw.POINTER_NAME).exists()


def test_shards_are_bounded(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    docs = _docs("wiki", 120)
    _write(tmp_path / "fam", tok_dir, tok, "wiki", docs, shard_tokens=300)
    gen = sw.current_generation(tmp_path / "fam")
    man = json.loads((gen / "manifest.json").read_text())
    longest = max(r["token_length"] for info in man["shards"]["train_shards"]
                  for r in pq.read_table(gen / info["doc_meta"]["filename"]).to_pylist())
    assert len(man["shards"]["train_shards"]) > 3
    for info in man["shards"]["train_shards"]:
        assert 300 <= info["num_tokens"] < 300 + longest or info is man["shards"]["train_shards"][-1]


# ---------------------------------------------------------------------------------------------------------------
# review cycle 1
# ---------------------------------------------------------------------------------------------------------------
def test_clean_exit_without_close_raises_and_discards(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    with pytest.raises(sw.ShardWriterError, match="without close"):
        with sw.FamilyShardWriter(fam, tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE) as w:
            d = _docs("wiki", 1)[0]
            w.add_document(sw.encode_bodies(tok, "wiki", [(None, d["text"])])[0], d)
    assert not (fam / sw.POINTER_NAME).exists() and list(fam.glob(".staging-*")) == []


def test_source_validation(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    mk = lambda srcs: sw.FamilyShardWriter(tmp_path / "x", tok, tok_dir, "wiki", sources=srcs, gate_config_sha256=GATE)  # noqa: E731
    good = dict(SOURCES[0])
    for bad, pat in (({**good, "revision": "main"}, "40-character"), ({**good, "revision": "A" * 40}, "40-character"),
                     ({k: v for k, v in good.items() if k != "name"}, "name"),
                     ({k: v for k, v in good.items() if k != "dataset_id"}, "dataset_id"),
                     ({**FIXED, "licence_url": None}, "licence_url"), ({**FIXED, "attribution_text": " "}, "attribution_text")):
        with pytest.raises(sw.ShardWriterError, match=pat):
            mk([bad])
    with pytest.raises(sw.ShardWriterError, match="duplicate source"):
        mk([good, good])
    with pytest.raises(sw.ShardWriterError):
        mk([])
    mk([FIXED]).abort()  # a complete fixed-licence entry is accepted


def test_unknown_source_id_is_refused_and_sources_are_in_the_manifest(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    w = sw.FamilyShardWriter(tmp_path / "fam", tok, tok_dir, "wiki", sources=[FIXED], gate_config_sha256=GATE)
    d = _docs("wiki", 1)[0]
    with pytest.raises(sw.ShardWriterError, match="source_id 'toy' has no entry"):
        w.add_document([50], d)
    w.abort()
    docs = [{**d, "source_id": "fixed", "licence": "cc0-1.0"} for d in _docs("wiki", 30)]
    man = _write(tmp_path / "ok", tok_dir, tok, "wiki", docs, sources=[FIXED])
    gen = sw.current_generation(tmp_path / "ok")
    on_disk = json.loads((gen / "manifest.json").read_text())
    entry = on_disk["sources"][0]
    assert (entry["name"], entry["revision"], entry["licence_url"], entry["attribution_text"]) == \
        ("fixed", "c" * 40, "https://example.org/cc0", "Fixed data, CC0.")
    meta = pq.read_table(gen / on_disk["shards"]["val"]["doc_meta"]["filename"]).to_pylist()
    assert {r["source"] for r in meta} <= {e["name"] for e in on_disk["sources"]}


def test_source_spec_to_dict_is_accepted(sep_tok, tmp_path):
    from v5 import stream_source as ss

    tok_dir, tok = sep_tok
    spec = ss.parse_spec({"schema": ss.SCHEMA, "name": "toy", "dataset_id": "org/toy", "revision": "d" * 40,
                          "file_globs": ["data/*.parquet"], "text_field": "text", "licence": "cc0-1.0",
                          "licence_url": "https://example.org/l", "attribution_text": "Toy.", "family": "wiki",
                          "provenance": "human", "max_download_bytes": 1000})
    _write(tmp_path / "fam", tok_dir, tok, "wiki", [{**d, "licence": "cc0-1.0"} for d in _docs("wiki", 30)],
           sources=[spec.to_dict()])
    man = json.loads((sw.current_generation(tmp_path / "fam") / "manifest.json").read_text())
    assert man["sources"][0]["revision"] == "d" * 40


def test_pointer_swap_retries_permission_errors(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    real, fails, sleeps = sw.os.replace, {"n": 4}, []

    def flaky(src, dst):
        if str(dst).endswith(sw.POINTER_NAME) and fails["n"] > 0:
            fails["n"] -= 1
            raise PermissionError(5, "Access is denied")
        return real(src, dst)

    monkeypatch.setattr(sw.os, "replace", flaky)
    monkeypatch.setattr(sw, "_SLEEP", sleeps.append)
    man = _write(fam, tok_dir, tok, "wiki", _docs("wiki", 80))
    assert len(sleeps) == 4 and sw.current_generation(fam).name == man["_generation"]
    assert sw.REPLACE_TRIES >= 10 and 4.0 <= sw.REPLACE_TRIES * sw.REPLACE_DELAY_S <= 6.0


def test_failed_swap_then_publish_generation_repoints(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    first = sw.current_generation(fam)
    real = sw.os.replace
    monkeypatch.setattr(sw, "_SLEEP", lambda _s: None)

    def always(src, dst):
        if str(dst).endswith(sw.POINTER_NAME):
            raise PermissionError(5, "Access is denied")
        return real(src, dst)

    monkeypatch.setattr(sw.os, "replace", always)
    with pytest.raises(sw.ShardWriterError, match="publish_generation"):
        _write(fam, tok_dir, tok, "wiki", _docs("wiki", 80))
    monkeypatch.setattr(sw.os, "replace", real)
    assert sw.current_generation(fam) == first
    pending = sw.unreferenced_generations(fam)
    assert len(pending) == 1 and sw.list_generations(fam) == sorted([first.name, pending[0]])
    assert list(fam.glob("CURRENT.json.*.tmp")) == []
    assert sw.publish_generation(fam, pending[0], family="wiki").name == pending[0]
    assert sw.current_generation(fam).name == pending[0] and sw.unreferenced_generations(fam) == [first.name]
    sw.publish_generation(fam, first.name, family="wiki")  # roll back works the same way
    assert sw.current_generation(fam) == first


@pytest.mark.skipif(sys.platform != "win32", reason="an open file blocks os.replace only on Windows")
def test_reader_holding_pointer_open_during_publish(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    first = sw.current_generation(fam)
    reader = open(fam / sw.POINTER_NAME, "rb")
    calls = []

    def sleeper(_s):
        calls.append(1)
        if len(calls) == 2:
            reader.close()

    monkeypatch.setattr(sw, "_SLEEP", sleeper)
    try:
        man = _write(fam, tok_dir, tok, "wiki", _docs("wiki", 80))
    finally:
        reader.close()
    assert len(calls) >= 2 and sw.current_generation(fam).name == man["_generation"] != first.name
    # reader that never lets go: close() fails clearly, then a later publish_generation succeeds
    reader = open(fam / sw.POINTER_NAME, "rb")
    monkeypatch.setattr(sw, "_SLEEP", lambda _s: None)
    try:
        with pytest.raises(sw.ShardWriterError, match="publish_generation"):
            _write(fam, tok_dir, tok, "wiki", _docs("wiki", 120))
    finally:
        reader.close()
    newest = [n for n in sw.unreferenced_generations(fam) if n != first.name][0]
    assert sw.publish_generation(fam, newest, family="wiki").name == newest


def test_publish_generation_refuses_bad_generations(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    gen = sw.current_generation(fam)
    with pytest.raises(sw.ShardWriterError, match="does not exist"):
        sw.publish_generation(fam, "gen-nope", family="wiki")
    for bad in ("..", "a:b", "a/b", ".hidden", ""):
        with pytest.raises(sw.ShardWriterError, match="invalid generation"):
            sw.publish_generation(fam, bad, family="wiki")
    with pytest.raises(sw.ShardWriterError, match="invalid generation"):
        sw.FamilyShardWriter(fam, tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE, generation="x:y")
    man = json.loads((gen / "manifest.json").read_text())
    shard = gen / man["shards"]["train_shards"][0]["filename"]
    raw = bytearray(shard.read_bytes())
    raw[0] ^= 0xFF
    shard.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256"):
        sw.publish_generation(fam, gen.name, family="wiki")


def test_pointer_digest_and_doc_meta_tampering_are_detected(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    gen = sw.current_generation(fam)
    man = json.loads((gen / "manifest.json").read_text())
    meta = gen / man["shards"]["val"]["doc_meta"]["filename"]
    good = meta.read_bytes()
    meta.write_bytes(good + b"x")
    with pytest.raises(sw.ShardWriterError, match="sha256"):
        sw.find_documents(fam, ids=["toy/1"])
    meta.write_bytes(good)
    assert sw.find_documents(fam, ids=["toy/1"])
    (gen / "manifest.json").write_text(json.dumps({**man, "family": "qa"}))
    with pytest.raises(sw.ShardWriterError, match="manifest_sha256"):
        sw.current_generation(fam)


def test_injected_dedup_checker(sep_tok, tmp_path):
    tok_dir, tok = sep_tok

    class Index:
        def __init__(self):
            self.ids = {"toy/7"}

        def seen(self, i):
            if i in self.ids:
                return True
            self.ids.add(i)
            return False

    w = sw.FamilyShardWriter(tmp_path / "fam", tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE, dedup=Index())
    docs = _docs("wiki", 8)
    for d in docs[:7]:
        w.add_document([50, 60], d)
    with pytest.raises(sw.ShardWriterError, match="duplicate document id"):
        w.add_document([50, 60], docs[7])
    assert len(w._id_keys) == 0  # no in-RAM id set when the checker is injected
    w.abort()


def test_text_sha_validation_and_record_not_retained(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    d = _docs("wiki", 1)[0]
    w = sw.FamilyShardWriter(tmp_path / "fam", tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE,
                             shuffle_buffer=8)
    with pytest.raises(sw.ShardWriterError, match="text_sha256"):
        w.add_document([50], {k: v for k, v in d.items() if k != "text"} | {"text_sha256": "XYZ"})
    w.add_document([50, 60], d)
    arr, meta = w._buffer[0]
    assert not hasattr(meta, "__dict__") and not any(isinstance(getattr(meta, k), dict) for k in meta.__slots__)
    assert "Document number" not in repr([getattr(meta, k) for k in meta.__slots__])
    w.abort()


def test_shuffle_buffer_is_capped_by_tokens(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    w = sw.FamilyShardWriter(tmp_path / "fam", tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE,
                             shuffle_buffer=1000, shuffle_buffer_tokens=50)
    for d in _docs("wiki", 40):
        w.add_document(list(range(50, 60)), d)  # 12 tokens framed
        assert w._buffer_tokens <= 50 and len(w._buffer) <= 4
    w.abort()


def test_doc_meta_is_written_in_row_groups(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    monkeypatch.setattr(sw, "DOC_META_ROW_GROUP", 7)
    _write(tmp_path / "fam", tok_dir, tok, "wiki", _docs("wiki", 60), shard_tokens=10_000_000, val_frac=0.4)
    gen = sw.current_generation(tmp_path / "fam")
    man = json.loads((gen / "manifest.json").read_text())
    info = man["shards"]["train_shards"][0]
    pf = pq.ParquetFile(str(gen / info["doc_meta"]["filename"]))
    assert pf.num_row_groups > 1 and pf.metadata.num_rows == info["raw_docs"]
    assert [r["doc_index"] for r in pf.read().to_pylist()] == list(range(info["raw_docs"]))
    assert len(sw.find_documents(tmp_path / "fam", licences=["mit", "cc0-1.0", "cc-by-4.0"])) == 60


def test_split_seed_is_separate_from_shuffle_seed(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    docs = _docs("wiki", 80)
    _write(tmp_path / "a", tok_dir, tok, "wiki", docs, seed=1, split_seed=9)
    _write(tmp_path / "b", tok_dir, tok, "wiki", docs, seed=2, split_seed=9)
    _write(tmp_path / "c", tok_dir, tok, "wiki", docs, seed=1, split_seed=10)
    def val(f):
        return sorted(pq.read_table(sw.current_generation(tmp_path / f) / "val.doc_meta.parquet")["id"].to_pylist())

    assert val("a") == val("b") != val("c")
    man = json.loads((sw.current_generation(tmp_path / "a") / "manifest.json").read_text())
    assert man["split_seed"] == 9 and man["shuffle"]["seed"] == 1
    assert sw.DEFAULT_SPLIT_SEED == 20261206


def test_code_path_column(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    _write(tmp_path / "fam", tok_dir, tok, "code", _docs("code", 30))
    rows = sw.find_documents(tmp_path / "fam", licences=["mit", "cc0-1.0", "cc-by-4.0"])
    assert all(r["path"] == f"pkg/mod{r['id'].split('/')[1]}.py" for r in rows)
    _write(tmp_path / "prose", tok_dir, tok, "wiki", _docs("wiki", 30))
    assert all(r["path"] is None for r in sw.find_documents(tmp_path / "prose", licences=["mit"]))


# ---------------------------------------------------------------------------------------------------------------
# review cycle 2
# ---------------------------------------------------------------------------------------------------------------
def _rec(i, family="wiki", **kw):
    return {"doc_id": f"t/{i}", "source_id": "toy", "licence": "mit", "family": family, "text": f"doc {i}", **kw}


class _FailingWrites:
    """File wrapper whose next ``write`` raises (default: a full disk)."""

    def __init__(self, fh, exc=None):
        self.fh, self.armed = fh, True
        self.exc = exc if exc is not None else OSError(28, "No space left on device (injected)")

    def write(self, b):
        if self.armed:
            self.armed = False
            raise self.exc
        return self.fh.write(b)

    def __getattr__(self, k):
        return getattr(self.fh, k)


class _SeenIndex:
    def __init__(self):
        self.ids = set()

    def seen(self, i):
        if i in self.ids:
            return True
        self.ids.add(i)
        return False


class _FakeDigestIndex:
    """Same check_and_add contract as lane B's ExactDedupIndex (claude/orrery-v5-b b00dfb9, v5/dedup_index.py:342):
    20-byte digest or ValueError; True when already present, else record it and return False."""

    def __init__(self):
        self.digests, self.calls = set(), []

    def check_and_add(self, digest: bytes) -> bool:
        if not isinstance(digest, (bytes, bytearray)) or len(digest) != 20:
            raise ValueError("digest must be 20 bytes")
        digest = bytes(digest)
        self.calls.append(digest)
        if digest in self.digests:
            return True
        self.digests.add(digest)
        return False


def _train_bound(w, start):
    j = start
    while w._is_val(f"t/{j}"):
        j += 1
    return j


def test_special_ids_inside_a_body_are_refused(sep_tok, tmp_path):
    import restamp_tokenizer as rt

    tok_dir, tok = sep_tok
    sep, eos, bos = tok.get_vocab()[formats.FILE_SEP], tok.convert_tokens_to_ids(formats.EOS), tok.bos_token_id
    assert {sep, eos} == rt.PRETRAIN_ALLOWED_LOW_IDS and bos == formats.SPECIAL_TOKEN_IDS[formats.BOS]
    fam = tmp_path / "fam"
    with sw.FamilyShardWriter(fam, tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE, val_frac=0.3) as w:
        for bad in (sep, bos, eos, formats.SPECIAL_TOKEN_IDS[formats.IM_START], formats.NUM_SPECIAL_TOKENS - 1, 0):
            with pytest.raises(sw.ShardWriterError, match="special"):
                w.add_document([50, 51, bad, 52], _rec(1000 + bad))
        assert w.state == "open"  # a refused body is a refusal, the writer stays usable
        for i in range(40):
            w.add_document([50, 51, 52 + i % 5], _rec(i))
        man = w.close()
    gen = sw.current_generation(fam)
    report = rt.scan_shard_set(gen, json.loads((gen / "manifest.json").read_text()))  # rule D1 accepts the set
    assert set(report["low_id_counts"]) == {sep, eos}
    assert report["low_id_counts"][sep] == report["low_id_counts"][eos] == man["total_documents"] == 40
    paths = [gen / s["filename"] for s in man["shards"]["train_shards"]]
    with PinnedShardLoader(paths, seq_len=8, batch_size=1, pin_memory=False, allow_epochs=True, doc_shuffle=True,
                           bos_id=sep) as ld:
        assert ld._doc_starts.shape[0] == man["doc_counts"]["train_raw_docs"]


def test_framing_ids_must_be_the_d1_allowed_ids(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    monkeypatch.setattr(sw, "PRETRAIN_ALLOWED_LOW_IDS", frozenset({2, 16}))
    with pytest.raises(sw.ShardWriterError, match="D1"):
        sw.FamilyShardWriter(tmp_path / "fam", tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE)
    assert list((tmp_path / "fam").glob(".staging-*")) == []


def test_write_error_fails_the_writer_and_close_refuses(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    first = sw.current_generation(fam)
    w = sw.FamilyShardWriter(fam, tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE, val_frac=0.3,
                             shard_tokens=10**6, dedup=_SeenIndex())
    for i in range(10):
        w.add_document([50, 51], _rec(i))
    st = w._train
    assert st is not None
    rows_before, tokens_before = len(st._rows["id"]), st.tokens
    st.fh = _FailingWrites(st.fh)
    with pytest.raises(OSError, match="injected"):
        w.add_document([50, 51], _rec(_train_bound(w, 10)))
    assert (len(st._rows["id"]), st.tokens) == (rows_before, tokens_before)  # bytes go first, then the doc_meta row
    assert w.state == "failed"
    with pytest.raises(sw.ShardWriterError, match="failed"):
        w.add_document([50, 51], _rec(10_000))
    with pytest.raises(sw.ShardWriterError, match="failed"):
        w.close()
    with pytest.raises(sw.ShardWriterError):
        w.close()
    assert sw.current_generation(fam) == first and sw.list_generations(fam) == [first.name]
    assert list(fam.glob(".staging-*")) == []


def test_dedup_error_fails_the_writer_even_when_the_caller_swallows_it(sep_tok, tmp_path):
    tok_dir, tok = sep_tok

    class Broken:
        def seen(self, _i):
            raise OSError("injected index I/O error")

    fam = tmp_path / "fam"
    with pytest.raises(sw.ShardWriterError, match="failed"):
        with sw.FamilyShardWriter(fam, tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE,
                                  dedup=Broken()) as w:
            with pytest.raises(OSError, match="injected"):
                w.add_document([50, 51], _rec(1))
            # the caller ignores the error and leaves the block normally
    assert not (fam / sw.POINTER_NAME).exists() and list(fam.glob(".staging-*")) == []
    assert sw.list_generations(fam) == []


def test_ids_seen_by_a_failed_build_must_be_discarded(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    idx = _SeenIndex()
    kw = dict(sources=SOURCES, gate_config_sha256=GATE, val_frac=0.3, shard_tokens=10**6)
    w = sw.FamilyShardWriter(fam, tok, tok_dir, "wiki", dedup=idx, **kw)
    for i in range(10):
        w.add_document([50, 51], _rec(i))
    j = _train_bound(w, 10)
    w._train.fh = _FailingWrites(w._train.fh)
    with pytest.raises(OSError, match="injected"):
        w.add_document([50, 51], _rec(j))
    with pytest.raises(sw.ShardWriterError, match="failed"):
        w.close()
    assert {f"t/{i}" for i in range(10)} | {f"t/{j}"} <= idx.ids  # the index recorded every id of the failed build
    # reusing that index for the rebuild wrongly refuses the documents: an injected index is per build
    with pytest.raises(sw.ShardWriterError, match="duplicate"):
        with sw.FamilyShardWriter(fam, tok, tok_dir, "wiki", dedup=idx, **kw) as w2:
            w2.add_document([50, 51], _rec(0))
    # a fresh per-build index rebuilds every document, including the one that failed
    with sw.FamilyShardWriter(fam, tok, tok_dir, "wiki", dedup=_SeenIndex(), **kw) as w3:
        for i in [*range(10), j, *range(100, 130)]:
            w3.add_document([50, 51], _rec(i))
        man = w3.close()
    assert man["total_documents"] == 41
    assert {r["id"] for r in sw.find_documents(fam, ids=[f"t/{j}"])} == {f"t/{j}"}


@pytest.mark.parametrize("tamper,pattern", [("shard_byte", "SHA-256"), ("doc_meta_rows", "row count"),
                                            ("doc_meta_bytes", "sha256")])
def test_staging_verification_blocks_publish(sep_tok, tmp_path, monkeypatch, tamper, pattern):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    first = sw.current_generation(fam)
    before = (fam / sw.POINTER_NAME).read_bytes()
    real_finish = sw._Stream.finish

    def finish(self):
        rec = real_finish(self)
        if self.split == "train":
            if tamper == "shard_byte":
                raw = bytearray(self.path.read_bytes())
                raw[0] ^= 0xFF
                self.path.write_bytes(bytes(raw))
            elif tamper == "doc_meta_rows":
                rec["doc_meta"]["rows"] += 1
            else:
                with open(self.meta_path, "ab") as fh:
                    fh.write(b"x")
        return rec

    monkeypatch.setattr(sw._Stream, "finish", finish)
    with pytest.raises(ValueError, match=pattern):
        _write(fam, tok_dir, tok, "wiki", _docs("wiki", 80))
    assert (fam / sw.POINTER_NAME).read_bytes() == before and sw.current_generation(fam) == first
    assert sw.list_generations(fam) == [first.name] and list(fam.glob(".staging-*")) == []


def test_digest_dedup_adapter_matches_lane_b_contract(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    idx = _FakeDigestIndex()
    a = sw.DigestDedupAdapter(idx)
    assert a.seen("toy/1") is False and a.seen("toy/1") is True and a.seen("toy/2") is False
    assert idx.calls[0] == idx.calls[1] == hashlib.sha1(b"toy/1").digest() and len(idx.calls[0]) == 20
    assert sw.DigestDedupAdapter.digest("toy/2") == hashlib.sha1(b"toy/2").digest()
    with pytest.raises(sw.ShardWriterError, match="check_and_add"):
        sw.DigestDedupAdapter(object())

    class NoneIndex:
        def check_and_add(self, _d):
            return None

    with pytest.raises(sw.ShardWriterError, match="bool"):
        sw.DigestDedupAdapter(NoneIndex()).seen("x")
    committed = _FakeDigestIndex()
    committed.check_and_add(hashlib.sha1(b"toy/29").digest())  # recorded by an earlier, committed build
    docs = _docs("wiki", 30)
    w = sw.FamilyShardWriter(tmp_path / "fam", tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE,
                             dedup=sw.DigestDedupAdapter(committed))
    for d in docs[:29]:
        w.add_document(sw.encode_bodies(tok, "wiki", [(None, d["text"])])[0], d)
    with pytest.raises(sw.ShardWriterError, match="duplicate document id"):
        w.add_document([50, 51], docs[29])
    assert w.state == "open" and len(w._id_keys) == 0
    assert w.close()["total_documents"] == 29
    assert len(committed.digests) == 30


def test_staging_rename_retries_permission_errors(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    real, fails, sleeps = sw.os.rename, {"n": 3}, []

    def flaky(src, dst):
        if Path(src).name.startswith(sw.STAGING_PREFIX) and fails["n"] > 0:
            fails["n"] -= 1
            raise PermissionError(5, "Access is denied (injected: a scanner holds a shard)")
        return real(src, dst)

    monkeypatch.setattr(sw.os, "rename", flaky)
    monkeypatch.setattr(sw, "_SLEEP", sleeps.append)
    man = _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    assert len(sleeps) == 3 and sw.current_generation(fam).name == man["_generation"]
    assert list(fam.glob(".staging-*")) == []


def test_staging_rename_failure_keeps_the_build_and_publish_staging_finishes_it(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    first = sw.current_generation(fam)
    real = sw.os.rename

    def always(src, dst):
        if Path(src).name.startswith(sw.STAGING_PREFIX):
            raise PermissionError(5, "Access is denied (injected)")
        return real(src, dst)

    monkeypatch.setattr(sw.os, "rename", always)
    monkeypatch.setattr(sw, "_SLEEP", lambda _s: None)
    with pytest.raises(sw.ShardWriterError, match="publish_staging") as ei:
        _write(fam, tok_dir, tok, "wiki", _docs("wiki", 80), generation="v5-named")
    staged = list(fam.glob(".staging-*"))
    assert len(staged) == 1 and staged[0].name in str(ei.value) and "v5-named" in str(ei.value)
    assert (staged[0] / "manifest.json").is_file() and sw.current_generation(fam) == first
    monkeypatch.setattr(sw.os, "rename", real)
    man = json.loads((staged[0] / "manifest.json").read_text())
    shard = staged[0] / man["shards"]["train_shards"][0]["filename"]
    good = shard.read_bytes()
    shard.write_bytes(bytes([good[0] ^ 0xFF]) + good[1:])
    with pytest.raises(ValueError, match="SHA-256"):
        sw.publish_staging(fam, staged[0].name, "v5-named", family="wiki")
    assert staged[0].is_dir() and sw.current_generation(fam) == first  # a refused staging dir is left in place
    shard.write_bytes(good)
    for bad in ("..", "generations", "x/.staging-1", staged[0].name + "x"):
        with pytest.raises(sw.ShardWriterError):
            sw.publish_staging(fam, bad, family="wiki")
    gen = sw.publish_staging(fam, staged[0].name, "v5-named", family="wiki")
    assert gen.name == "v5-named" and sw.current_generation(fam) == gen and not staged[0].exists()
    verify_manifest(gen, tokenizer_dir=tok_dir)
    assert (resolve_manifest_tokenizer_dir(man["tokenizer_dir"], gen / "manifest.json") / "tokenizer.json").is_file()


def test_record_licence_and_source_family_must_match(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    qa_src = {"name": "qa_src", "dataset_id": "org/qa", "revision": "e" * 40, "family": "qa"}
    wiki_src = {"name": "wiki_src", "dataset_id": "org/wiki", "revision": "f" * 40, "family": "wiki"}
    w = sw.FamilyShardWriter(tmp_path / "fam", tok, tok_dir, "wiki", sources=[FIXED, SOURCES[0], qa_src, wiki_src],
                             gate_config_sha256=GATE)
    with pytest.raises(sw.ShardWriterError, match="licence 'mit'.*'cc0-1.0'"):
        w.add_document([50], _rec(1, source_id="fixed"))
    with pytest.raises(sw.ShardWriterError, match="family 'qa'"):
        w.add_document([50], _rec(2, source_id="qa_src"))
    assert w.state == "open"
    w.add_document([50], _rec(3, source_id="fixed", licence="cc0-1.0"))
    w.add_document([50], _rec(4, source_id="toy", licence="anything-per-document"))
    w.add_document([50], _rec(5, source_id="wiki_src"))
    w.abort()


def test_manifest_shuffle_scope(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    assert _write(tmp_path / "a", tok_dir, tok, "wiki", _docs("wiki", 30), shuffle_buffer=0)["shuffle"]["scope"] == "none"
    assert _write(tmp_path / "b", tok_dir, tok, "wiki", _docs("wiki", 30), shuffle_buffer=1)["shuffle"]["scope"] == "none"
    assert _write(tmp_path / "c", tok_dir, tok, "wiki", _docs("wiki", 30), shuffle_buffer=8)["shuffle"]["scope"] == "buffer"


def test_generation_name_rules():
    for bad in ("gen.", "gen ", "CON", "con.txt", "Nul", "aux", "PRN.x", "COM1", "lpt9.bin", "COM\u00b9", "a?b", "a*b",
                "a<b", "a>b", "a|b", 'a"b', "a\tb"):
        with pytest.raises(sw.ShardWriterError, match="invalid generation"):
            sw._check_generation_name(bad)
    for ok in ("gen-0123abcd", "v5.1", "console", "COM10", "con-x", "nul_1"):
        assert sw._check_generation_name(ok) == ok


# ---------------------------------------------------------------------------------------------------------------
# review cycle 3
# ---------------------------------------------------------------------------------------------------------------
def _open_writer(fam, tok_dir, tok, family, docs, **kw):
    kw.setdefault("sources", SOURCES)
    kw.setdefault("shard_tokens", 400)
    kw.setdefault("val_frac", 0.2)
    w = sw.FamilyShardWriter(fam, tok, tok_dir, family, gate_config_sha256=GATE, **kw)
    for b, d in zip(sw.encode_bodies(tok, family, [(d["path"] if family == "code" else None, d["text"]) for d in docs]), docs):
        w.add_document(b, d)
    return w


@pytest.mark.parametrize("damage", ["shard_byte", "missing_shard", "manifest_edit"])
def test_identical_rebuild_never_points_at_an_unverified_existing_generation(sep_tok, tmp_path, damage):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    a = _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))["_generation"]
    b = _write(fam, tok_dir, tok, "wiki", _docs("wiki", 80))["_generation"]
    ga = fam / "generations" / a
    man_a = json.loads((ga / "manifest.json").read_text())
    shard = ga / man_a["shards"]["train_shards"][-1]["filename"]
    if damage == "shard_byte":
        raw = bytearray(shard.read_bytes())
        raw[0] ^= 0xFF
        shard.write_bytes(bytes(raw))
    elif damage == "missing_shard":
        shard.unlink()
    else:  # same name, different manifest bytes
        (ga / "manifest.json").write_text(json.dumps({**man_a, "note": "edited"}, indent=2, sort_keys=True))
    w = _open_writer(fam, tok_dir, tok, "wiki", _docs("wiki", 40))  # identical content -> the same gen- name as A
    with pytest.raises(sw.ShardWriterError, match="already exists") as ei:
        w.close()
    staged = list(fam.glob(".staging-*"))
    assert w.state == "staged" and len(staged) == 1
    assert staged[0].name in str(ei.value) and str(ga) in str(ei.value)
    assert sw.current_generation(fam).name == b  # CURRENT never moved to the unverified directory
    sw.publish_staging(fam, staged[0].name, "a-rebuilt", family="wiki")  # the kept build is usable
    gen = sw.current_generation(fam)
    assert gen.name == "a-rebuilt" and sw._verify_generation_dir(gen, family="wiki")["total_documents"] == 40


def test_identical_rebuild_onto_an_intact_generation_reuses_it(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    a = _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))["_generation"]
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 80))
    assert _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))["_generation"] == a
    assert sw.current_generation(fam).name == a and list(fam.glob(".staging-*")) == []
    assert len(sw.list_generations(fam)) == 2


def test_named_generation_collision_keeps_the_build(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    w = _open_writer(fam, tok_dir, tok, "wiki", _docs("wiki", 40), generation="v5-x")
    other = _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40), generation="v5-x")  # same name AND same content
    assert other["_generation"] == "v5-x"
    before = (fam / sw.POINTER_NAME).read_bytes()
    with pytest.raises(sw.ShardWriterError, match="already exists") as ei:
        w.close()
    staged = list(fam.glob(".staging-*"))
    assert w.state == "staged" and len(staged) == 1 and staged[0].name in str(ei.value)
    assert (fam / sw.POINTER_NAME).read_bytes() == before  # named generations are immutable: never re-pointed here
    with pytest.raises(sw.ShardWriterError, match="already exists"):  # checked before any work, too
        sw.FamilyShardWriter(fam, tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE, generation="v5-x")
    assert list(fam.glob(".staging-*")) == staged


def _staged_build(fam, tok_dir, tok, family, docs, monkeypatch, **kw):
    """A finished, verified build left in staging because its rename kept failing."""
    real = sw.os.rename

    def always(src, dst):
        if Path(src).name.startswith(sw.STAGING_PREFIX):
            raise PermissionError(5, "Access is denied (injected)")
        return real(src, dst)

    monkeypatch.setattr(sw.os, "rename", always)
    monkeypatch.setattr(sw, "_SLEEP", lambda _s: None)
    w = _open_writer(fam, tok_dir, tok, family, docs, **kw)
    with pytest.raises(sw.ShardWriterError, match="publish_staging"):
        w.close()
    monkeypatch.setattr(sw.os, "rename", real)
    assert w.state == "staged"
    return w.staging


def test_publish_staging_refuses_wrong_family_prefix_and_taken_names(sep_tok, tmp_path, monkeypatch):
    import shutil

    tok_dir, tok = sep_tok
    wiki = tmp_path / "wiki"
    first = _write(wiki, tok_dir, tok, "wiki", _docs("wiki", 40))["_generation"]
    code_stg = _staged_build(tmp_path / "code", tok_dir, tok, "code", _docs("code", 30), monkeypatch)
    moved = wiki / code_stg.name
    shutil.move(str(code_stg), str(moved))  # a code build left over in (or copied into) the wiki family dir
    with pytest.raises(sw.ShardWriterError, match="family 'code' is not 'wiki'"):
        sw.publish_staging(wiki, moved.name, family="wiki")
    assert moved.is_dir() and sw.current_generation(wiki).name == first
    shutil.rmtree(moved)
    stg = _staged_build(wiki, tok_dir, tok, "wiki", _docs("wiki", 80), monkeypatch)
    plain = wiki / "finished-build"
    shutil.copytree(stg, plain)  # a complete build, but not a staging directory
    with pytest.raises(sw.ShardWriterError, match="is not a .staging"):
        sw.publish_staging(wiki, plain.name, family="wiki")
    assert sw.current_generation(wiki).name == first
    with pytest.raises(sw.ShardWriterError, match="already exists"):
        sw.publish_staging(wiki, stg.name, first, family="wiki")
    assert stg.is_dir() and sw.current_generation(wiki).name == first
    with pytest.raises(sw.ShardWriterError, match="unknown family"):
        sw.publish_staging(wiki, stg.name, family="nope")
    assert sw.publish_staging(wiki, stg.name, family="wiki") == sw.current_generation(wiki)


@pytest.mark.parametrize("field,value,pattern", [("schema", "something-else", "schema"), ("family", "qa", "family")])
def test_publish_generation_refuses_wrong_schema_or_family(sep_tok, tmp_path, field, value, pattern):
    import shutil

    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    gen = sw.current_generation(fam)
    other = fam / "generations" / "edited"
    shutil.copytree(gen, other)
    man = json.loads((other / "manifest.json").read_text())
    (other / "manifest.json").write_text(json.dumps({**man, field: value}, indent=2, sort_keys=True))
    verify_manifest(other)  # shards and doc ranges are still fine: only the identity field is wrong
    with pytest.raises(sw.ShardWriterError, match=pattern):
        sw.publish_generation(fam, "edited", family="wiki")
    assert sw.current_generation(fam) == gen


@pytest.mark.parametrize("exc", [RuntimeError("injected non-OSError"), KeyboardInterrupt()])
def test_non_oserror_faults_fail_the_writer(sep_tok, tmp_path, exc):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    w = sw.FamilyShardWriter(fam, tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE, val_frac=0.3,
                             shard_tokens=10**6)
    for i in range(10):
        w.add_document([50, 51], _rec(i))
    w._train.fh = _FailingWrites(w._train.fh, exc)
    with pytest.raises(type(exc)):
        w.add_document([50, 51], _rec(_train_bound(w, 10)))
    assert w.state == "failed"
    with pytest.raises(sw.ShardWriterError, match="failed"):
        w.close()
    assert list(fam.glob(".staging-*")) == [] and sw.list_generations(fam) == []

    class Broken:
        def seen(self, _i):
            raise exc

    w2 = sw.FamilyShardWriter(fam, tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE, dedup=Broken())
    with pytest.raises(type(exc)):
        w2.add_document([50, 51], _rec(1))
    assert w2.state == "failed"
    with pytest.raises(sw.ShardWriterError, match="failed"):
        w2.add_document([50, 51], _rec(2))
    w2.abort()
    assert list(fam.glob(".staging-*")) == []


def test_pointer_failure_leaves_state_renamed_and_a_complete_generation(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"

    def boom(*a, **k):
        raise OSError("injected pointer failure")

    w = _open_writer(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    monkeypatch.setattr(sw, "_write_pointer", boom)
    with pytest.raises(sw.ShardWriterError, match="family='wiki'") as ei:
        w.close()
    assert w.state == "renamed"
    w.abort()  # a no-op now
    (name,) = sw.list_generations(fam)
    assert name in str(ei.value) and list(fam.glob(".staging-*")) == []
    sw._verify_generation_dir(fam / "generations" / name, family="wiki")
    monkeypatch.undo()
    assert sw.publish_generation(fam, name, family="wiki") == sw.current_generation(fam)


def test_gens_fsync_failure_names_the_complete_generation(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    real = sw._fsync_dir

    def fsync(path):
        if Path(path).name == sw.GENERATIONS_DIR:
            raise OSError("injected directory fsync failure")
        return real(path)

    w = _open_writer(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    monkeypatch.setattr(sw, "_fsync_dir", fsync)
    with pytest.raises(sw.ShardWriterError, match="publish_generation") as ei:
        w.close()
    (name,) = sw.list_generations(fam)
    assert w.state == "renamed" and name in str(ei.value)


def test_framing_ids_must_be_exactly_eos_and_file_sep(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    monkeypatch.setattr(sw.formats, "EOS_ID", 3)
    with pytest.raises(sw.ShardWriterError, match="D1"):
        sw.FamilyShardWriter(tmp_path / "fam", tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE)
