"""Extra edge-case coverage for the loader series (L-SC, C2-5, C4-4, C5-PK) and the two shard builders.

Complements test_loader_sidecars_combined.py (and the factory builder tests): ast x best_fit combined, pad/ast
contracts, builder failure paths. CPU only, no tokenizer download.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
for p in (str(ROOT), str(ROOT / "orrery-zero" / "factory"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_loader_sidecars_combined as C  # noqa: E402
import test_build_ast_spans as TA  # noqa: E402
import test_build_midtrain_shards as TM  # noqa: E402
import build_ast_spans as B  # noqa: E402
import build_midtrain_shards as M  # noqa: E402
from orrery.data_pipeline import PinnedShardLoader, SidecarSpec  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------
# loader: ast x best_fit (plan: "later x {ast} x {best_fit}")
# ---------------------------------------------------------------------------------------------------------------
def _ast_pack_loader(paths, seed=0, **kw) -> PinnedShardLoader:
    specs = {
        "echo": SidecarSpec(C.write_echo_sidecars(paths), fill_inserted=C.FILL_INS, fill_pad=C.FILL_PAD),
        "ast": SidecarSpec(C.write_ast_sidecars(paths), fill_inserted=0, fill_pad=0),
    }
    return PinnedShardLoader(
        paths, seq_len=64, batch_size=2, pin_memory=False, allow_epochs=True, epoch_seed=seed, sidecars=specs,
        pack_mode="best_fit", pack_buffer_docs=7, pad_id=C.PAD, bos_id=C.BOS, eos_id=C.EOS, fim_ids=C.FIM_IDS,
        fim_rate=1.0, fim_mode="ast", fim_ast_fraction=0.9, **kw,
    )


@pytest.fixture()
def shards(tmp_path):
    return C.make_corpus_shards(tmp_path, seed=7)


def test_ast_with_best_fit_pack_resume_is_exact_and_pads_stay_unmarked(shards):
    def grab(ld, n):
        out = []
        for _ in range(n):
            x, y, s = ld.next_batch("cpu")
            xs = x.numpy()
            pad = xs == C.PAD
            # pad positions carry the declared pad fills and the -100 label; no ast mark on a pad
            assert (s["ast"].numpy()[pad] == 0).all() and (s["echo"].numpy()[pad] == C.FILL_PAD).all()
            assert (y.numpy()[pad] == -100).all()
            out.append((xs.copy(), y.numpy().copy(), s["ast"].numpy().copy(), s["echo"].numpy().copy()))
        return out

    with _ast_pack_loader(shards, 5) as full:
        want = grab(full, 60)
    with _ast_pack_loader(shards, 5) as a:
        got = grab(a, 23)
        state = a.state_dict()
    with _ast_pack_loader(shards, 5) as b:
        b.load_state_dict(state)
        got += grab(b, 37)
    for g, w in zip(got, want):
        for gi, wi in zip(g, w):
            assert np.array_equal(gi, wi)


def test_ast_with_pack_still_obeys_eos_after_mid_and_row_length(shards):
    with _ast_pack_loader(shards, 2) as ld:
        for _ in range(40):
            x, _, _ = ld.next_batch("cpu")
            assert x.shape[1] == 64
            for row in x.tolist():
                if C.FIM_IDS[2] in row and C.EOS in row[row.index(C.FIM_IDS[2]):]:
                    assert row.index(C.EOS, row.index(C.FIM_IDS[2])) > row.index(C.FIM_IDS[2])
                # FIM sentinels never appear twice in a row more than the three-id set allows per segment
                assert row.count(C.FIM_IDS[2]) <= row.count(C.FIM_IDS[0]) + 1


def test_next_batch_is_two_tuple_without_sidecars_even_with_pack_absent(shards):
    with PinnedShardLoader(shards, seq_len=32, batch_size=2, pin_memory=False, allow_epochs=True) as ld:
        out = ld.next_batch("cpu")
    assert len(out) == 2


# ---------------------------------------------------------------------------------------------------------------
# build_ast_spans: edge cases
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def enc():
    return TA.Enc()


def _pairs_of(marks):
    return TA._pairs(marks)


def test_ast_not_framed_and_empty_code_are_unmarked_and_counted(enc):
    stats: dict = {}
    body = enc.encode(b"a.py\nx = 1\n")
    cases = {
        "no_sep": np.array([5, *body, TA.EOS], dtype=np.uint16),
        "no_eos": np.array([TA.SEP, *body], dtype=np.uint16),
        "too_short": np.array([TA.SEP, TA.EOS], dtype=np.uint16),
        "empty_code": np.array([TA.SEP, *enc.encode(b"a.py\n"), TA.EOS], dtype=np.uint16),
    }
    for d in cases.values():
        assert (B.mark_document(d, enc.tk, TA.SEP, TA.EOS, stats=stats) == 0).all()
    assert stats["unparsed_reasons"] == {"not_framed": 3, "empty_code": 1}


def test_ast_non_ascii_and_crlf_python_marks_stay_on_real_nodes(enc):
    import ast as pyast

    for code in ('x = "caf\u00e9"\ndef f(a):\n    return a\n', "def f(a):\r\n    return a\r\n\r\nx = f(1)\r\n"):
        d = enc.doc("m.py", code)
        marks = B.mark_document(d, enc.tk, TA.SEP, TA.EOS)
        pairs = _pairs_of(marks)
        assert pairs, "a parsed document must carry at least one balanced span"
        assert marks[0] == 0 and marks[-1] == 0
        nodes = {pyast.get_source_segment(code, n) for n in pyast.walk(pyast.parse(code)) if hasattr(n, "end_lineno")}
        for _, a, b in pairs:
            text = b"".join(enc.tk.bytes_of(int(t)) for t in d[a : b + 1]).decode().strip()
            assert text in nodes, repr(text)


def test_ast_mark_shard_equals_per_document_marks_and_flags_trailing_partial(enc):
    docs = [enc.doc("a.py", TA.PY_OK), enc.doc("b.c", "int x;\n"), enc.doc("c.py", "def g(x):\n    return x\n")]
    partial = np.array([TA.SEP, *enc.encode(b"d.py\nx = 1\n")], dtype=np.uint16)  # no <eos>
    tokens = np.concatenate([*docs, partial])
    stats: dict = {}
    got = B.mark_shard(tokens, enc.tk, TA.SEP, TA.EOS, stats=stats)
    want = np.concatenate([B.mark_document(d, enc.tk, TA.SEP, TA.EOS) for d in docs] + [np.zeros(partial.shape[0], np.uint8)])
    assert np.array_equal(got, want) and got.shape == tokens.shape
    assert stats["unparsed_reasons"]["trailing_partial_document"] == 1
    assert (got[-partial.shape[0]:] == 0).all()
    # balance holds per doc: starts == ends inside every document
    off = 0
    for d in docs:
        m = got[off : off + d.shape[0]]
        assert int(((m & 7) != 0).sum()) == int((((m >> 3) & 7) != 0).sum())
        off += d.shape[0]


def test_ast_build_failure_paths(tmp_path, enc):
    sd, tokens = TA._write_shard_dir(tmp_path / "a", enc) if (tmp_path / "a").mkdir() is None else (None, None)
    man_path = sd / "manifest.json"
    good = man_path.read_text(encoding="utf-8")
    man = json.loads(good)
    # (1) wrong num_tokens
    bad = json.loads(good)
    bad["shards"]["train_shards"][0]["num_tokens"] += 1
    man_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest says"):
        B.build(sd, tmp_path / "o1")
    # (2) tokenizer.json sha mismatch
    bad = json.loads(good)
    bad["tokenizer_json_sha256"] = "0" * 64
    man_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer_json_sha256"):
        B.build(sd, tmp_path / "o2")
    # (3) missing framing ids
    bad = json.loads(good)
    del bad["eos_token_id"]
    man_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="eos_token_id"):
        B.build(sd, tmp_path / "o3")
    man_path.write_text(good, encoding="utf-8")
    assert man["file_sep_token_id"] == TA.SEP
    # (4) deterministic: two builds are byte-identical
    r1, r2 = B.build(sd, tmp_path / "o4"), B.build(sd, tmp_path / "o5")
    assert (tmp_path / "o4" / "train_000.astb").read_bytes() == (tmp_path / "o5" / "train_000.astb").read_bytes()
    assert r1["sidecars"][0]["sha256"] == r2["sidecars"][0]["sha256"]
    # (5) no mark ever lands on a <file_sep> or <eos> position of the whole shard
    marks = np.fromfile(tmp_path / "o4" / "train_000.astb", dtype=np.uint8)
    assert (marks[(tokens == TA.SEP) | (tokens == TA.EOS)] == 0).all()


# ---------------------------------------------------------------------------------------------------------------
# build_midtrain_shards: edge cases
# ---------------------------------------------------------------------------------------------------------------
S = M.Segment


def test_midtrain_encoder_contract_refusals():
    with pytest.raises(ValueError, match="different number"):
        M.encode_documents(TM._docs(2), lambda texts: [[100]] * (len(texts) - 1))
    with pytest.raises(ValueError, match="must differ"):
        M.encode_documents(TM._docs(1), TM.encode, doc_start_id=2, eos_id=2)
    with pytest.raises(ValueError, match="fixed special"):
        M.encode_documents(TM._docs(1), TM.encode, doc_start_id=99)
    with pytest.raises(ValueError, match="outside"):  # content id at/over vocab_size
        M.encode_documents(TM._docs(1), TM.encode, vocab_size=150)
    with pytest.raises(ValueError, match="outside"):  # content encoded to the <eos> id
        M.encode_documents(TM._docs(1), lambda texts: [[2, 100] for _ in texts])
    # an empty document (no segments) has no supervised token
    with pytest.raises(ValueError, match="no supervised"):
        M.encode_documents([[]], TM.encode)


def test_midtrain_empty_segments_are_skipped_and_doc_framing_masks():
    (tokens, mask), = M.encode_documents([[S(""), S("hi"), S("", supervised=False)]], TM.encode)
    assert tokens.tolist() == [15, 100 + ord("h"), 100 + ord("i"), 2]
    assert mask.tolist() == [0, 1, 1, 1]  # <doc_start> is context, <eos> is supervised


def test_midtrain_build_refusals_and_per_doc_sharding(tmp_path):
    with pytest.raises(ValueError, match="shard_tokens"):
        M.build(tmp_path / "a", TM._docs(2), TM._docs(1), TM.encode, tokenizer_json_sha256="0" * 64,
                tokenizer_dir_rel="../t", vocab_size=512, shard_tokens=0)
    with pytest.raises(ValueError, match="at least one document"):
        M.build(tmp_path / "b", TM._docs(2), [], TM.encode, tokenizer_json_sha256="0" * 64,
                tokenizer_dir_rel="../t", vocab_size=512)
    with pytest.raises(ValueError, match="at least one document"):
        M.build(tmp_path / "c", [], TM._docs(1), TM.encode, tokenizer_json_sha256="0" * 64,
                tokenizer_dir_rel="../t", vocab_size=512)
    # shard cap smaller than any doc: every doc gets its own shard, none is split
    out = tmp_path / "d"
    man = M.build(out, TM._docs(5), TM._docs(1, "v"), TM.encode, tokenizer_json_sha256="0" * 64,
                  tokenizer_dir_rel="../t", vocab_size=512, shard_tokens=1)
    recs = man["shards"]["train_shards"]
    assert len(recs) == 5 and man["doc_counts"] == {"train": 5, "val": 1}
    total = 0
    for r, s in zip(recs, man["sidecars"]["lossmask"]["train_shards"]):
        t = np.fromfile(out / r["filename"], dtype="<u2")
        m = np.fromfile(out / s["filename"], dtype=np.uint8)
        assert t.shape == m.shape and t[0] == 15 and t[-1] == 2 and int((t == 15).sum()) == 1
        assert hashlib.sha256((out / r["filename"]).read_bytes()).hexdigest() == r["sha256"]
        assert hashlib.sha256((out / s["filename"]).read_bytes()).hexdigest() == s["sha256"]
        assert r["num_tokens"] == t.shape[0] and s["num_bytes"] == m.shape[0]
        total += t.shape[0]
    assert man["token_counts"]["train"] == total


def test_midtrain_build_is_deterministic(tmp_path):
    kw = dict(tokenizer_json_sha256="0" * 64, tokenizer_dir_rel="../t", vocab_size=512, shard_tokens=300)
    a = M.build(tmp_path / "a", TM._docs(20), TM._docs(3, "v"), TM.encode, **kw)
    b = M.build(tmp_path / "b", TM._docs(20), TM._docs(3, "v"), TM.encode, **kw)
    assert a == b
    for r in a["shards"]["train_shards"]:
        assert (tmp_path / "a" / r["filename"]).read_bytes() == (tmp_path / "b" / r["filename"]).read_bytes()


def test_midtrain_loader_labels_exact_under_pack_and_manifest_sidecars(tmp_path):
    out, man = TM._build(tmp_path)
    paths = [out / r["filename"] for r in man["shards"]["train_shards"]]
    from orrery.data_pipeline import sidecar_specs_from_manifest
    specs = sidecar_specs_from_manifest(man, out)
    assert specs["lossmask"].fill_pad == 0
    with PinnedShardLoader(paths, seq_len=64, batch_size=2, pin_memory=False, allow_epochs=True, bos_id=15, eos_id=2,
                           fim_rate=1.0, fim_ids=(10, 11, 12), manifest_kind=man["kind"], sidecars=specs,
                           loss_mask_sidecar="lossmask", pack_mode="best_fit", pack_buffer_docs=6, pad_id=3) as ld:
        saw_pad = False
        for _ in range(40):
            x, y, s = ld.next_batch("cpu")
            m, pad = s["lossmask"], x == 3
            saw_pad |= bool(pad.any())
            assert (y[pad] == -100).all() and (m[pad] == 0).all()
            assert ((y == -100) == (m == 0)).all()
            assert (y[m == 1] == x[m == 1]).all()
        assert saw_pad


def _midtrain_fim_loader(out, man, pack: bool) -> PinnedShardLoader:
    from orrery.data_pipeline import sidecar_specs_from_manifest
    paths = [out / r["filename"] for r in man["shards"]["train_shards"]]
    kw = dict(pack_mode="best_fit", pack_buffer_docs=6, pad_id=3) if pack else {}
    return PinnedShardLoader(paths, seq_len=64, batch_size=2, pin_memory=False, allow_epochs=True, bos_id=15,
                             eos_id=2, fim_rate=1.0, fim_ids=(10, 11, 12), manifest_kind=man["kind"],
                             sidecars=sidecar_specs_from_manifest(man, out), loss_mask_sidecar="lossmask", **kw)


def _midtrain_segments(row: np.ndarray) -> list[tuple[int, int]]:
    cuts = np.flatnonzero(row == 15).tolist()
    if not cuts or cuts[0] != 0:
        cuts.insert(0, 0)
    return list(zip(cuts, cuts[1:] + [row.shape[0]]))


@pytest.mark.parametrize("pack", [False, True])
def test_midtrain_fully_supervised_docs_get_fim_despite_their_context_doc_start(tmp_path, pack):
    """The builder writes each document's own delimiter (doc-start, ``bos_id``) with mask 0; that delimiter is never
    rewritten, so it must not count as unsupervised content that blocks FIM for its document."""
    docs = [[S("fully supervised body text, document " + str(i))] for i in range(40)]
    man = M.build(tmp_path / "mid", docs, docs[:3], TM.encode, tokenizer_json_sha256="0" * 64,
                  tokenizer_dir_rel="../t", vocab_size=512, shard_tokens=400)
    n_sent = 0
    with _midtrain_fim_loader(tmp_path / "mid", man, pack) as ld:
        for _ in range(50):
            x, y, s = ld.next_batch("cpu")
            xs, m = x.numpy(), s["lossmask"].numpy()
            inserted = np.isin(xs, (10, 11, 12))
            n_sent += int(inserted.sum())
            assert (m[inserted] == 1).all(), "inserted sentinels are supervised (fill_inserted=1)"
            assert ((y == -100) == (s["lossmask"] == 0)).all()
            assert (m[xs == 15] == 0).all(), "the doc-start stays in place as context"
    assert n_sent > 0, "fim_rate=1.0 over fully supervised documents must produce FIM sentinels"


@pytest.mark.parametrize("pack", [False, True])
def test_midtrain_segment_with_unsupervised_content_is_never_fim_rewritten(tmp_path, pack):
    """Mixed set: half the documents carry real mask-0 context; FIM happens, but never inside those documents."""
    docs = [
        [S("context the model must not learn " + str(i) + "\n", supervised=False), S("answer text " + str(i))]
        if i % 2 else [S("fully supervised body text, document " + str(i))]
        for i in range(40)
    ]
    man = M.build(tmp_path / "mid", docs, docs[:3], TM.encode, tokenizer_json_sha256="0" * 64,
                  tokenizer_dir_rel="../t", vocab_size=512, shard_tokens=400)
    saw_fim = saw_masked = 0
    with _midtrain_fim_loader(tmp_path / "mid", man, pack) as ld:
        for _ in range(50):
            x, _, s = ld.next_batch("cpu")
            for row, mrow in zip(x.numpy(), s["lossmask"].numpy()):
                real = row != 3 if pack else np.ones(row.shape[0], dtype=bool)
                row, mrow = row[real], mrow[real]
                for a, b in _midtrain_segments(row):
                    body0 = a + 1 if row[a] == 15 else a  # the segment's own doc-start is context by design
                    fimmed = bool(np.isin(row[a:b], (10, 11, 12)).any())
                    saw_fim += int(fimmed)
                    if (mrow[body0:b] == 0).any():
                        saw_masked += 1
                        assert not fimmed, f"a segment with unsupervised content was FIM-rewritten: {row[a:b].tolist()}"
    assert saw_fim > 0 and saw_masked > 0
