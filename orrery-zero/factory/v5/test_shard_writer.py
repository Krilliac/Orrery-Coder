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
from orrery.data_pipeline import PinnedShardLoader, compute_tokenizer_sha256, verify_manifest  # noqa: E402
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir  # noqa: E402

GATE = "b" * 64
SOURCES = [{"dataset_id": "org/toy", "revision": "a" * 40}]


@pytest.fixture(scope="module")
def prose_tok():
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
    kw.setdefault("shard_tokens", 400)
    kw.setdefault("val_frac", 0.2)
    with sw.FamilyShardWriter(family_dir, tok, tok_dir, family, sources=SOURCES, gate_config_sha256=GATE, **kw) as w:
        bodies = sw.encode_bodies(tok, family, [(d["path"] if family == "code" else None, d["text"]) for d in docs])
        for b, d in zip(bodies, docs):
            w.add_document(b, d)
        return w.close()


def _read_shard(gen: Path, name: str) -> np.ndarray:
    return np.fromfile(gen / name, dtype="<u2")


def test_round_trip_real_loader(prose_tok, tmp_path):
    tok_dir, tok = prose_tok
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


def test_doc_meta_matches_tokens_exactly(prose_tok, tmp_path):
    tok_dir, tok = prose_tok
    docs = _docs("qa", 50)
    by_id = {d["doc_id"]: d for d in docs}
    _write(tmp_path / "fam", tok_dir, tok, "qa", docs)
    gen = sw.current_generation(tmp_path / "fam")
    man = json.loads((gen / "manifest.json").read_text())
    eos = tok.convert_tokens_to_ids(formats.EOS)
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
            assert seg[-1] == eos
            assert seg[:-1].tolist() == tok(d["text"], add_special_tokens=False)["input_ids"] or seg[:-1].tolist() == \
                sw.encode_bodies(tok, "qa", [(None, d["text"])])[0]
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


def test_code_framing_literal_when_tokenizer_has_no_file_sep(prose_tok, tmp_path):
    import build_multilang_shards as bms

    tok_dir, tok = prose_tok
    assert tok.get_vocab().get(formats.FILE_SEP) is None
    docs = _docs("code", 20)
    _write(tmp_path / "fam", tok_dir, tok, "code", docs)
    gen = sw.current_generation(tmp_path / "fam")
    man = json.loads((gen / "manifest.json").read_text())
    assert man["file_sep_encoding"] == "literal-bytes" and man["file_sep_token_id"] is None
    by_id = {d["doc_id"]: d for d in docs}
    info = man["shards"]["val"]
    tokens = _read_shard(gen, info["filename"])
    row = pq.read_table(gen / info["doc_meta"]["filename"]).to_pylist()[0]
    d = by_id[row["id"]]
    want = bms.encode_documents(tok, [(d["path"], d["text"])], None)[0]
    assert tokens[row["token_offset"]: row["token_offset"] + row["token_length"]].tolist() == want.tolist()


def test_prose_family_has_no_file_sep(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    _write(tmp_path / "fam", tok_dir, tok, "books_pd", _docs("books_pd", 20))
    gen = sw.current_generation(tmp_path / "fam")
    man = json.loads((gen / "manifest.json").read_text())
    assert man["file_sep_token_id"] is None and man["document_format"] == "{text}<eos>"
    assert tok.get_vocab()[formats.FILE_SEP] not in _read_shard(gen, man["shards"]["val"]["filename"]).tolist()


def test_uint16_overflow_is_a_hard_error(prose_tok, tmp_path):
    tok_dir, tok = prose_tok
    rec = _docs("wiki", 1)[0]
    with sw.FamilyShardWriter(tmp_path / "fam", tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE) as w:
        with pytest.raises(sw.TokenOverflowError, match="uint16"):
            w.add_document([5, 70000, 6], rec)
        with pytest.raises(sw.TokenOverflowError):
            w.add_document([-1], rec)
        with pytest.raises(sw.TokenOverflowError, match="vocabulary"):
            w.add_document([len(tok)], rec)
    assert not (tmp_path / "fam" / sw.POINTER_NAME).exists()
    assert list((tmp_path / "fam").glob(".staging-*")) == []


def test_bad_inputs_are_refused(prose_tok, tmp_path):
    tok_dir, tok = prose_tok
    rec = _docs("wiki", 1)[0]
    with pytest.raises(sw.ShardWriterError, match="gate_config"):
        sw.FamilyShardWriter(tmp_path / "a", tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256="xyz")
    with pytest.raises(sw.ShardWriterError, match="unknown family"):
        sw.FamilyShardWriter(tmp_path / "b", tok, tok_dir, "nope", sources=SOURCES, gate_config_sha256=GATE)
    with sw.FamilyShardWriter(tmp_path / "c", tok, tok_dir, "wiki", sources=SOURCES, gate_config_sha256=GATE) as w:
        with pytest.raises(sw.ShardWriterError, match="family"):
            w.add_document([5], {**rec, "family": "qa"})
        with pytest.raises(sw.ShardWriterError, match="non-empty"):
            w.add_document([], rec)
        w.add_document([5, 6], rec)
        w.add_document([5, 6], rec)  # same doc_id twice
        with pytest.raises(sw.ShardWriterError, match="duplicate"):
            w.close()
    assert not (tmp_path / "c" / sw.POINTER_NAME).exists()


def test_crash_mid_write_keeps_previous_generation(prose_tok, tmp_path, monkeypatch):
    tok_dir, tok = prose_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    first = sw.current_generation(fam)
    before = (fam / sw.POINTER_NAME).read_bytes()
    calls = {"n": 0}
    real = sw._write_doc_meta

    def boom(path, rows):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("injected crash while writing a shard sidecar")
        real(path, rows)

    monkeypatch.setattr(sw, "_write_doc_meta", boom)
    with pytest.raises(OSError, match="injected"):
        _write(fam, tok_dir, tok, "wiki", _docs("wiki", 80))
    assert (fam / sw.POINTER_NAME).read_bytes() == before and sw.current_generation(fam) == first
    verify_manifest(first, tokenizer_dir=tok_dir)
    assert [p.name for p in (fam / "generations").iterdir()] == [first.name]
    assert list(fam.glob(".staging-*")) == []


def test_crash_between_rename_and_pointer_swap(prose_tok, tmp_path, monkeypatch):
    tok_dir, tok = prose_tok
    fam = tmp_path / "fam"
    _write(fam, tok_dir, tok, "wiki", _docs("wiki", 40))
    first = sw.current_generation(fam)

    def boom(*a, **k):
        raise OSError("injected crash before the pointer swap")

    monkeypatch.setattr(sw, "_write_pointer", boom)
    with pytest.raises(OSError, match="injected"):
        _write(fam, tok_dir, tok, "wiki", _docs("wiki", 80))
    assert sw.current_generation(fam) == first
    verify_manifest(first, tokenizer_dir=tok_dir)
    for g in (fam / "generations").iterdir():  # an unreferenced generation is complete, never half-written
        verify_manifest(g, tokenizer_dir=tok_dir)


def test_killed_writer_leaves_only_stale_staging(prose_tok, tmp_path):
    tok_dir, tok = prose_tok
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


def test_second_generation_swaps_pointer(prose_tok, tmp_path):
    tok_dir, tok = prose_tok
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


def test_shuffle_is_deterministic_and_seed_dependent(prose_tok, tmp_path):
    tok_dir, tok = prose_tok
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


def test_licence_counts_and_takedown_lookup(prose_tok, tmp_path):
    tok_dir, tok = prose_tok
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


def test_empty_validation_is_refused(prose_tok, tmp_path):
    tok_dir, tok = prose_tok
    with pytest.raises(sw.ShardWriterError, match="validation"):
        _write(tmp_path / "fam", tok_dir, tok, "wiki", _docs("wiki", 3), val_frac=1e-9)
    assert not (tmp_path / "fam" / sw.POINTER_NAME).exists()


def test_shards_are_bounded(prose_tok, tmp_path):
    tok_dir, tok = prose_tok
    docs = _docs("wiki", 120)
    _write(tmp_path / "fam", tok_dir, tok, "wiki", docs, shard_tokens=300)
    gen = sw.current_generation(tmp_path / "fam")
    man = json.loads((gen / "manifest.json").read_text())
    longest = max(r["token_length"] for info in man["shards"]["train_shards"]
                  for r in pq.read_table(gen / info["doc_meta"]["filename"]).to_pylist())
    assert len(man["shards"]["train_shards"]) > 3
    for info in man["shards"]["train_shards"]:
        assert 300 <= info["num_tokens"] < 300 + longest or info is man["shards"]["train_shards"][-1]
