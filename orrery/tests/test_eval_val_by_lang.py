"""``orrery.eval_val_by_lang``: per-language validation bpb that reproduces the trainer's ``evaluate_val``.

CPU only, tiny random models built from ``OrreryConfig``; nothing is read from a real checkpoint or run directory.
The tiny tokenizer has no ``<|file_sep|>``, so documents open with ``<bos>`` (id 1), the tool's fallback start token.
"""
from __future__ import annotations

import gc
import json
import math
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.eval_val_by_lang as evl  # noqa: E402
import orrery.train_lm as train_lm  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.tests.test_audit_train import _gqa_cfg  # noqa: E402
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir  # noqa: E402

CPU = torch.device("cpu")
SEQ = 32
BOS = 1
VOCAB = 512


@pytest.fixture(scope="module")
def tok():
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(str(tiny_tokenizer_dir()), local_files_only=True)


@pytest.fixture(scope="module")
def table(tok):
    t = train_lm.build_val_byte_table(tok, VOCAB)
    assert t is not None
    return t


def _model(seed: int, intra: bool = True) -> train_lm.OrreryForCausalLM:
    torch.manual_seed(seed)
    return train_lm.OrreryForCausalLM(OrreryConfig(**_gqa_cfg(vocab_size=VOCAB, intra_doc_mask=intra))).eval()


def _decode(tok):
    return lambda ids: tok.decode(ids, skip_special_tokens=False)


def _one_row_doc(tok, path: str, rng: np.random.Generator) -> list[int]:
    """Exactly SEQ tokens: <bos>, the path header, then random filler (ids >= 4)."""
    head = [BOS] + tok.encode(path + "\n", add_special_tokens=False)
    assert len(head) < SEQ
    return head + rng.integers(4, 256, SEQ - len(head)).tolist()


def _free_docs(tok, spec: list[tuple[str, int]], seed: int) -> list[int]:
    """A stream of documents with arbitrary lengths: (path, n_filler_tokens)."""
    rng = np.random.default_rng(seed)
    out: list[int] = []
    for path, n in spec:
        out += [BOS] + tok.encode(path + "\n", add_special_tokens=False) + rng.integers(4, 256, n).tolist()
    return out


def _write_bin(path: Path, ids: list[int]) -> Path:
    np.asarray(ids, dtype="<u2").tofile(path)
    return path


PATHS = ["src/a.py", "lib/b.rs", "web/c.html", "x/Makefile", "d/e.py", "q/f.md", "g/h.rs", "z/Dockerfile"]


def _row_doc_slice(tok, tmp_path: Path):
    rng = np.random.default_rng(3)
    docs = [_one_row_doc(tok, p, rng) for p in PATHS]
    ids = [t for d in docs for t in d]
    return _write_bin(tmp_path / "val.bin", ids), docs


# --------------------------------------------------------------------------------------
# path -> language
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("path,lang", [
    ("src/lib.rs", "rust"), ("a/B.PY", "python"), ("x/Makefile", "makefile"), ("x/GNUmakefile", "makefile"),
    ("d/Dockerfile", "dockerfile"), ("d/Dockerfile.dev", "dockerfile"), ("d/CMakeLists.txt", "cmake"),
    ("m/x.cmake", "cmake"), ("a/run.bat", "batch"), ("a/p.psm1", "powershell"), ("a/u.hpp", "cpp"), ("a/u.h", "c"),
    ("a/u.tsx", "typescript"), ("a/u.yml", "yaml"), ("a/u.kts", "kotlin"), ("a/noext", "other"),
    ("a/u.cshtml", "other"), ("a\\win\\p.go", "go"), ("", "other"), ("a/", "other"),
])
def test_language_of_path(path, lang):
    assert evl.language_of_path(path) == lang


def test_document_without_a_complete_path_header_is_not_guessed(tok):
    flat = torch.tensor([BOS] + tok.encode("src/a.py", add_special_tokens=False))  # no newline: header cut off
    assert evl.document_languages(flat, BOS, _decode(tok)) == [evl.UNATTRIBUTED]


def test_path_header_stops_at_the_next_document_start(tok):
    # A one-token document directly followed by another: the second path must not leak into the first.
    flat = torch.tensor([BOS, BOS] + tok.encode("a.rs\n", add_special_tokens=False))
    assert evl.document_languages(flat, BOS, _decode(tok)) == [evl.UNATTRIBUTED, "rust"]


# --------------------------------------------------------------------------------------
# equivalence with the trainer's evaluate_val
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("intra", [True, False])
@pytest.mark.parametrize("eval_bs", [1, 3])
def test_overall_matches_trainer_evaluate_val(tok, table, tmp_path, intra, eval_bs):
    ids = _free_docs(tok, [("a.py", 40), ("b.rs", 75), ("c.md", 20), ("d.py", 90), ("e.go", 61), ("f.rs", 33)], seed=1)
    ids = ids[: (len(ids) // SEQ) * SEQ]
    val = _write_bin(tmp_path / "val.bin", ids)
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=eval_bs, val_tokens=10**6, max_batches=None)
    attr = evl.build_attribution(batches, table, BOS, _decode(tok))
    model = _model(0, intra)
    res = evl.result_for("m", {}, attr, evl.score_model(model, attr, CPU))
    tr = train_lm.evaluate_val(model, batches, CPU, with_raw=True, byte_table=table)
    assert res["overall"]["tokens"] == tr["val_tokens"]
    assert res["overall"]["bytes"] == tr["val_bytes"]
    assert res["packed_doc_mask"] is tr["val_packed_doc_mask"] is intra
    assert res["overall"]["bpb"] == pytest.approx(tr["val_bpb"], rel=1e-5)
    assert res["overall"]["nll_nats"] == pytest.approx(tr["_raw_val_nll"], rel=1e-5)
    assert res["overall"]["val_loss"] == pytest.approx(tr["_raw_val_loss"], rel=1e-5)


def test_max_batches_selects_the_same_rows_as_the_trainer_val_batches(tok, table, tmp_path):
    val, _ = _row_doc_slice(tok, tmp_path)
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=2, val_tokens=10**6, max_batches=5)
    assert sum(int(b.shape[0]) for b in batches) == 5
    attr = evl.build_attribution(batches, table, BOS, _decode(tok))
    model = _model(1)
    res = evl.result_for("m", {}, attr, evl.score_model(model, attr, CPU))
    tr = train_lm.evaluate_val(model, batches, CPU, with_raw=True, byte_table=table)
    assert res["overall"]["tokens"] == tr["val_tokens"] == 5 * (SEQ - 1)
    assert res["overall"]["bpb"] == pytest.approx(tr["val_bpb"], rel=1e-5)


def test_verify_trainer_block_reports_agreement(tok, table, tmp_path):
    val, _ = _row_doc_slice(tok, tmp_path)
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=2, val_tokens=10**6, max_batches=None)
    attr = evl.build_attribution(batches, table, BOS, _decode(tok))
    (res,) = evl.evaluate_checkpoints([("m", {}, lambda: _model(2))], attr, CPU, verify_trainer=True, byte_table=table)
    chk = res["trainer_check"]
    assert chk["tokens_match"] and chk["bytes_match"] and chk["rel_diff"] < 1e-5


def test_each_model_is_moved_to_the_scoring_device(tok, table, tmp_path, monkeypatch):
    # score_model moves only the batches; a model left on the CPU fails in forward under --device cuda.
    val, _ = _row_doc_slice(tok, tmp_path)
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=2, val_tokens=10**6, max_batches=None)
    attr = evl.build_attribution(batches, table, BOS, _decode(tok))
    seen: list[torch.device] = []

    class _Stop(Exception):
        pass

    def fake_score(model, attr_, device):
        seen.append(next(model.parameters()).device)
        raise _Stop

    monkeypatch.setattr(evl, "score_model", fake_score)
    with pytest.raises(_Stop):
        evl.evaluate_checkpoints([("m", {}, lambda: _model(2))], attr, torch.device("meta"))
    assert seen == [torch.device("meta")]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_scoring_matches_cpu(tok, table, tmp_path):
    val, _ = _row_doc_slice(tok, tmp_path)
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=2, val_tokens=10**6, max_batches=None)
    attr = evl.build_attribution(batches, table, BOS, _decode(tok))
    (cpu,) = evl.evaluate_checkpoints([("m", {}, lambda: _model(2))], attr, CPU)
    (gpu,) = evl.evaluate_checkpoints([("m", {}, lambda: _model(2))], attr, torch.device("cuda"))
    assert gpu["overall"]["bpb"] == pytest.approx(cpu["overall"]["bpb"], rel=1e-3)


# --------------------------------------------------------------------------------------
# per-language attribution
# --------------------------------------------------------------------------------------
def test_attribution_counts_follow_the_documents(tok, table, tmp_path):
    spec = [("a.py", 40), ("b.rs", 75), ("c.md", 20), ("d.py", 90), ("e.noext", 61), ("f.rs", 33)]
    ids = _free_docs(tok, spec, seed=1)
    ids = ids[: (len(ids) // SEQ) * SEQ]
    val = _write_bin(tmp_path / "val.bin", ids)
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=1, val_tokens=10**6, max_batches=None)
    attr = evl.build_attribution(batches, table, BOS, _decode(tok))

    # Independent oracle: walk the stream; a position is a scored target unless it opens a row.
    langs = [evl.language_of_path(p) for p, _ in spec]
    owner: list[str] = []
    doc_index: list[int] = []
    for d, ((p, n), lang) in enumerate(zip(spec, langs)):
        length = 1 + len(tok.encode(p + "\n", add_special_tokens=False)) + n
        owner += [lang] * length
        doc_index += [d] * length
    exp_tokens: dict[str, int] = {}
    exp_bytes: dict[str, int] = {}
    exp_docs: dict[str, set[int]] = {}
    for pos in range(len(ids)):
        if pos % SEQ == 0:
            continue
        lang = owner[pos]
        exp_tokens[lang] = exp_tokens.get(lang, 0) + 1
        exp_bytes[lang] = exp_bytes.get(lang, 0) + int(table[ids[pos]])
        exp_docs.setdefault(lang, set()).add(doc_index[pos])
    assert attr.tokens == exp_tokens
    assert attr.bytes == exp_bytes
    assert attr.docs == {k: len(v) for k, v in exp_docs.items()}
    assert set(attr.languages) == {"python", "rust", "markdown", "other"}
    cov = attr.coverage()
    assert cov["other_docs"] == 1 and cov["unattributed_tokens"] == 0
    assert cov["named_language_token_fraction"] == pytest.approx(1 - exp_tokens["other"] / sum(exp_tokens.values()))


def test_tokens_before_the_first_document_start_are_unattributed(tok, table, tmp_path):
    rng = np.random.default_rng(0)
    ids = rng.integers(4, 256, 10).tolist() + _one_row_doc(tok, "a.py", rng)
    ids = ids + rng.integers(4, 256, SEQ * 2 - len(ids) % (SEQ * 2)).tolist() if len(ids) % SEQ else ids
    ids = ids[: (len(ids) // SEQ) * SEQ]
    val = _write_bin(tmp_path / "val.bin", ids)
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=1, val_tokens=10**6, max_batches=None)
    attr = evl.build_attribution(batches, table, BOS, _decode(tok))
    assert attr.tokens[evl.UNATTRIBUTED] == 9  # the first 10 tokens: row 0 scores positions 1..9 only before the start


def test_per_language_nll_equals_scoring_that_languages_rows_alone(tok, table, tmp_path):
    """Each document is exactly one row, so a row's loss does not depend on its neighbours (with or without the mask)."""
    val, docs = _row_doc_slice(tok, tmp_path)
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=1, val_tokens=10**6, max_batches=None)
    attr = evl.build_attribution(batches, table, BOS, _decode(tok))
    model = _model(7)
    res = evl.result_for("m", {}, attr, evl.score_model(model, attr, CPU))
    by_lang: dict[str, list[torch.Tensor]] = {}
    for p, d in zip(PATHS, docs):
        by_lang.setdefault(evl.language_of_path(p), []).append(torch.tensor([d]))
    assert set(res["per_language"]) == set(by_lang)
    for lang, rows in by_lang.items():
        tr = train_lm.evaluate_val(model, rows, CPU, with_raw=True, byte_table=table)
        got = res["per_language"][lang]
        assert got["tokens"] == tr["val_tokens"]
        assert got["bytes"] == tr["val_bytes"]
        assert got["docs"] == len(rows)
        assert got["nll_nats"] == pytest.approx(tr["_raw_val_nll"], rel=1e-5)
        assert got["bpb"] == pytest.approx(tr["val_bpb"], rel=1e-5)
    assert sum(v["nll_nats"] for v in res["per_language"].values()) == pytest.approx(res["overall"]["nll_nats"], rel=1e-9)
    assert sum(v["tokens"] for v in res["per_language"].values()) == res["overall"]["tokens"]


def test_languages_with_different_losses_are_reported_separately(tok, table, tmp_path):
    """A model that is good on one language only must show it per language, not average it away."""
    val, docs = _row_doc_slice(tok, tmp_path)
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=1, val_tokens=10**6, max_batches=None)
    attr = evl.build_attribution(batches, table, BOS, _decode(tok))
    res = evl.result_for("m", {}, attr, evl.score_model(_model(11), attr, CPU))
    bpbs = {k: v["bpb"] for k, v in res["per_language"].items()}
    assert len({round(v, 6) for v in bpbs.values()}) > 1
    assert min(bpbs.values()) < res["overall"]["bpb"] < max(bpbs.values())


# --------------------------------------------------------------------------------------
# several checkpoints
# --------------------------------------------------------------------------------------
def _fake_result(label, bpb):
    return {"label": label, "overall": {"bpb": bpb}}


def test_rank_labels_orders_by_overall_bpb_with_stable_ties_and_missing_last():
    res = [_fake_result("a", 1.5), _fake_result("b", 0.9), _fake_result("c", None), _fake_result("d", 0.9),
           _fake_result("e", float("nan")), _fake_result("f", 1.2)]
    assert evl.rank_labels(res) == ["b", "d", "f", "a", "c", "e"]


def test_several_checkpoints_are_scored_one_at_a_time_and_ranked(tok, table, tmp_path):
    val, _ = _row_doc_slice(tok, tmp_path)
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=2, val_tokens=10**6, max_batches=None)
    attr = evl.build_attribution(batches, table, BOS, _decode(tok))
    live: list[weakref.ref] = []
    seen_alive_at_load: list[int] = []

    def loader(seed):
        def load():
            gc.collect()
            seen_alive_at_load.append(sum(1 for r in live if r() is not None))
            m = _model(seed)
            live.append(weakref.ref(m))
            return m
        return load

    seeds = [4, 5, 6, 7]
    entries = [(f"s{s}", {"seed": s}, loader(s)) for s in seeds]
    results = evl.evaluate_checkpoints(entries, attr, CPU)
    assert seen_alive_at_load == [0, 0, 0, 0], "a previous model was still alive when the next one was loaded"
    assert [r["label"] for r in results] == ["s4", "s5", "s6", "s7"]
    ranking = evl.rank_labels(results)
    by_bpb = sorted(results, key=lambda r: r["overall"]["bpb"])
    assert ranking == [r["label"] for r in by_bpb]
    assert len(set(r["overall"]["bpb"] for r in results)) == 4  # different weights give different scores
    # The ranking is not input order for these seeds (guards a ranking that just echoes the input).
    assert ranking != [r["label"] for r in results]


# --------------------------------------------------------------------------------------
# CLI end to end (save_pretrained export dirs, --average)
# --------------------------------------------------------------------------------------
def _export(tmp_path: Path, name: str, seed: int) -> Path:
    d = tmp_path / name
    model = _model(seed)
    model.save_pretrained(str(d))
    for f in Path(tiny_tokenizer_dir()).iterdir():
        (d / f.name).write_bytes(f.read_bytes())
    return d


def test_cli_compares_checkpoints_and_an_average(tok, tmp_path):
    val, _ = _row_doc_slice(tok, tmp_path)
    a, b = _export(tmp_path, "ckpt_a", 21), _export(tmp_path, "ckpt_b", 22)
    out = tmp_path / "res.json"
    rc = evl.main([
        "--checkpoint", str(a), "--checkpoint", str(b), "--average", str(a), str(a), "--average", str(a), str(b),
        "--val", str(val), "--seq-len", str(SEQ), "--eval-batch-size", "2", "--verify-trainer", "--out", str(out),
    ])
    assert rc == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["schema"] == evl.SCHEMA
    labels = [c["label"] for c in d["checkpoints"]]
    assert labels == ["ckpt_a", "ckpt_b", "avg(ckpt_a+ckpt_a)", "avg(ckpt_a+ckpt_b)"]
    bp = {c["label"]: c["overall"]["bpb"] for c in d["checkpoints"]}
    assert bp["avg(ckpt_a+ckpt_a)"] == pytest.approx(bp["ckpt_a"], rel=1e-6)  # the average of a model with itself is that model
    assert bp["avg(ckpt_a+ckpt_b)"] != pytest.approx(bp["ckpt_a"], rel=1e-6)
    assert d["ranking"] == sorted(labels, key=lambda l: (bp[l], labels.index(l)))
    for c in d["checkpoints"]:
        assert c["trainer_check"]["rel_diff"] < 1e-5
        assert set(c["per_language"]) == {"python", "rust", "html", "makefile", "markdown", "dockerfile"}
        assert c["overall"]["docs"] == len(PATHS)
    assert d["attribution"]["named_language_token_fraction"] == 1.0
    assert d["val"]["scored_tokens"] == len(PATHS) * (SEQ - 1)


def test_cli_composition_only_builds_no_model(tok, tmp_path, monkeypatch):
    val, _ = _row_doc_slice(tok, tmp_path)
    monkeypatch.setattr(evl, "_load_hf", lambda *_: pytest.fail("a model was loaded"))
    out = tmp_path / "comp.json"
    rc = evl.main(["--composition-only", "--val", str(val), "--tokenizer-dir", str(tiny_tokenizer_dir()),
                   "--seq-len", str(SEQ), "--out", str(out)])
    assert rc == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["checkpoints"] == [] and d["composition"]["python"]["docs"] == 2


def test_cli_refuses_a_slice_with_no_attributable_documents(tok, tmp_path):
    ids = np.random.default_rng(0).integers(4, 256, SEQ * 3).tolist()  # no document start token at all
    val = _write_bin(tmp_path / "val.bin", ids)
    with pytest.raises(ValueError, match="no document start token"):
        evl.main(["--composition-only", "--val", str(val), "--tokenizer-dir", str(tiny_tokenizer_dir()), "--seq-len", str(SEQ)])


def test_cli_refuses_when_nothing_maps_to_a_named_language(tok, tmp_path):
    rng = np.random.default_rng(0)
    ids = [t for _ in range(3) for t in _one_row_doc(tok, "x/unknown.zzz", rng)]
    val = _write_bin(tmp_path / "val.bin", ids)
    rc = evl.main(["--composition-only", "--val", str(val), "--tokenizer-dir", str(tiny_tokenizer_dir()), "--seq-len", str(SEQ)])
    assert rc == 2


def test_resolve_val_path_reads_the_manifest_of_a_shard_directory(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"shards": {"val": {"filename": "gen-val.bin"}}}), encoding="utf-8")
    assert evl.resolve_val_path(tmp_path) == tmp_path / "gen-val.bin"
    with pytest.raises(FileNotFoundError):
        evl.resolve_val_path(_empty(tmp_path))


def _empty(tmp_path: Path) -> Path:
    d = tmp_path / "nomanifest"
    d.mkdir()
    return d


def test_bpb_helper_refuses_zero_bytes_by_reporting_none():
    assert evl._bpb(1.0, 0) is None
    assert evl._bpb(math.log(2.0) * 8, 8) == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# clean figure, largest documents, families
# --------------------------------------------------------------------------------------
HEX_ID = 100   # stands in for the "\x" token (the tiny tokenizer has none)
DIGIT_ID = 53  # a token whose text contains a digit


def _doc_with(tok, path: str, seed: int, n_special: int, special: int) -> list[int]:
    """One row: <bos>, header, then filler with exactly ``n_special`` copies of ``special`` among the scored targets."""
    rng = np.random.default_rng(seed)
    head = [BOS] + tok.encode(path + "\n", add_special_tokens=False)
    filler = rng.integers(110, 256, SEQ - len(head)).tolist()  # never HEX_ID / DIGIT_ID
    for i in range(n_special):
        filler[i] = special
    return head + filler


def _attr_for(tok, table, tmp_path, docs, **kw):
    val = _write_bin(tmp_path / "v.bin", [t for d in docs for t in d])
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=1, val_tokens=10**6, max_batches=None)
    return batches, evl.build_attribution(batches, table, BOS, _decode(tok), hex_token_id=HEX_ID, **kw)


def test_digit_token_table_marks_tokens_with_digits(tok):
    t = evl.digit_token_table(tok, VOCAB)
    assert bool(t[tok.convert_tokens_to_ids("7")]) and not bool(t[tok.convert_tokens_to_ids("a")])


def test_clean_figure_excludes_hex_documents_and_lists_them(tok, table, tmp_path):
    docs = [_doc_with(tok, "a.py", 1, 0, HEX_ID), _doc_with(tok, "b.rs", 2, 20, HEX_ID), _doc_with(tok, "c.go", 3, 3, HEX_ID),
            _doc_with(tok, "icons_rc.py", 4, 20, HEX_ID)]
    batches, attr = _attr_for(tok, table, tmp_path, docs, params=evl.FamilyParams(hex_threshold=0.30))
    excluded = [attr.describe_doc(k) for k in attr.excluded_slots()]
    assert [e["path"] for e in excluded] == ["b.rs", "icons_rc.py"]
    assert all(e["tokens"] == SEQ - 1 and e["hex_fraction"] > 0.3 for e in excluded)
    model = _model(3)
    res = evl.result_for("m", {}, attr, evl.score_model(model, attr, CPU))
    keep = [torch.tensor([docs[0]]), torch.tensor([docs[2]])]
    tr = train_lm.evaluate_val(model, keep, CPU, with_raw=True, byte_table=table)
    clean = res["overall_clean"]
    assert clean["tokens"] == tr["val_tokens"] and clean["bytes"] == tr["val_bytes"] and clean["docs"] == 2
    assert clean["bpb"] == pytest.approx(tr["val_bpb"], rel=1e-5)
    assert clean["excluded_docs"] == 2
    assert res["overall"]["tokens"] == 4 * (SEQ - 1)  # the raw figure is still the whole slice
    assert res["overall"]["bpb"] != pytest.approx(clean["bpb"], rel=1e-6)


def test_hex_threshold_is_strictly_greater_and_configurable(tok, table, tmp_path):
    k = 9
    docs = [_doc_with(tok, "a.py", 1, k, HEX_ID), _doc_with(tok, "b.py", 2, 0, HEX_ID)]
    edge = k / (SEQ - 1)
    _, at_edge = _attr_for(tok, table, tmp_path, docs, params=evl.FamilyParams(hex_threshold=edge))
    assert at_edge.excluded_slots() == []                      # exactly at the threshold: kept
    _, below = _attr_for(tok, table, tmp_path, docs, params=evl.FamilyParams(hex_threshold=edge - 1e-9))
    assert [below.doc_paths[s] for s in below.excluded_slots()] == ["a.py"]
    _, off = _attr_for(tok, table, tmp_path, docs, params=evl.FamilyParams(hex_threshold=1.0))
    assert off.excluded_slots() == []


def test_without_a_hex_token_the_clean_figure_equals_the_raw_one(tok, table, tmp_path):
    docs = [_doc_with(tok, "a.py", 1, 20, HEX_ID), _doc_with(tok, "b.py", 2, 0, HEX_ID)]
    val = _write_bin(tmp_path / "v.bin", [t for d in docs for t in d])
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=1, val_tokens=10**6, max_batches=None)
    attr = evl.build_attribution(batches, table, BOS, _decode(tok), hex_token_id=None)
    res = evl.result_for("m", {}, attr, evl.score_model(_model(3), attr, CPU))
    assert res["overall_clean"]["bpb"] == pytest.approx(res["overall"]["bpb"], rel=1e-12)
    assert res["overall_clean"]["excluded_docs"] == 0


def test_largest_docs_are_ranked_by_tokens_and_match_the_trainer_per_document(tok, table, tmp_path):
    spec = [("a.py", 10), ("b.rs", 100), ("c.md", 60), ("d.go", 30)]
    ids = _free_docs(tok, spec, seed=2)
    ids = ids[: (len(ids) // SEQ) * SEQ]
    val = _write_bin(tmp_path / "v.bin", ids)
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=1, val_tokens=10**6, max_batches=None)
    attr = evl.build_attribution(batches, table, BOS, _decode(tok), hex_token_id=HEX_ID)
    res = evl.result_for("m", {}, attr, evl.score_model(_model(5, intra=False), attr, CPU), top_docs=2)
    top = res["largest_docs"]
    assert [d["path"] for d in top] == ["b.rs", "c.md"]
    assert top[0]["tokens"] >= top[1]["tokens"]
    assert {"bpb", "tokens", "bytes", "nll_nats", "language", "family", "index"} <= set(top[0])
    assert top[0]["bpb"] == pytest.approx(top[0]["nll_nats"] / (top[0]["bytes"] * math.log(2.0)))
    full = evl.result_for("m", {}, attr, evl.score_model(_model(5, intra=False), attr, CPU), top_docs=99)["largest_docs"]
    assert sum(d["tokens"] for d in full) == res["overall"]["tokens"]
    assert evl.result_for("m", {}, attr, evl.score_model(_model(5, intra=False), attr, CPU), top_docs=0)["largest_docs"] == []


def test_a_documents_nll_is_the_sum_of_its_tokens_even_across_rows(tok, table, tmp_path):
    ids = _free_docs(tok, [("a.py", 100), ("b.py", 20)], seed=9)
    ids = ids[: (len(ids) // SEQ) * SEQ]
    val = _write_bin(tmp_path / "v.bin", ids)
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=1, val_tokens=10**6, max_batches=None)
    attr = evl.build_attribution(batches, table, BOS, _decode(tok), hex_token_id=HEX_ID)
    score = evl.score_model(_model(5, intra=False), attr, CPU)
    assert math.fsum(score.doc_nll) == pytest.approx(math.fsum(score.nll.values()), rel=1e-9)
    assert sum(attr.doc_tokens) == attr.total_tokens and sum(attr.doc_bytes) == attr.total_bytes


@pytest.mark.parametrize("args,expected", [
    ((500, 0.31, 0.0, 0.5), "hex_blob"),
    ((500, 0.30, 0.0, 0.5), "normal"),                           # hex rule is strictly greater
    ((1000, 0.0, 0.11, 0.04), "data_table/numeric"),
    ((999, 0.0, 0.11, 0.04), "normal"),                          # too short for the ratio to mean anything
    ((1000, 0.0, 0.10, 0.04), "normal"),                         # digit rule is strictly greater
    ((1000, 0.0, 0.11, 0.05), "normal"),                         # distinct rule is strictly less
    ((40000, 0.0, 0.0, 0.5), "giant(>32k tokens)"),
    ((32768, 0.0, 0.0, 0.5), "normal"),
    ((40000, 0.5, 0.2, 0.01), "hex_blob"),                       # first rule wins
    ((40000, 0.0, 0.2, 0.01), "data_table/numeric"),
])
def test_family_rule_table(args, expected):
    assert evl.classify_family(*args, evl.FamilyParams()) == expected


def test_families_are_assigned_per_document_and_sum_to_the_overall(tok, table, tmp_path):
    hexdoc = _doc_with(tok, "blob.py", 1, 20, HEX_ID)
    normal = _doc_with(tok, "n.py", 2, 0, HEX_ID)
    giant = _free_docs(tok, [("g.py", 2 * SEQ)], seed=3)  # about three rows, so more than SEQ scored tokens
    ids = hexdoc + normal + giant
    ids = ids[: (len(ids) // SEQ) * SEQ]
    val = _write_bin(tmp_path / "v.bin", ids)
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=1, val_tokens=10**6, max_batches=None)
    attr = evl.build_attribution(batches, table, BOS, _decode(tok), hex_token_id=HEX_ID,
                                 params=evl.FamilyParams(giant_tokens=SEQ))
    fam = {attr.doc_paths[k]: attr.doc_family[k] for k in range(1, len(attr.doc_paths))}
    assert fam == {"blob.py": "hex_blob", "n.py": "normal", "g.py": "giant(>32k tokens)"}
    res = evl.result_for("m", {}, attr, evl.score_model(_model(2), attr, CPU))
    assert set(res["per_family"]) == {"hex_blob", "normal", "giant(>32k tokens)"}
    assert sum(v["tokens"] for v in res["per_family"].values()) == res["overall"]["tokens"]
    assert sum(v["nll_nats"] for v in res["per_family"].values()) == pytest.approx(res["overall"]["nll_nats"], rel=1e-9)
    assert res["per_family"]["hex_blob"]["docs"] == 1


def test_table_family_needs_digits_and_a_repeated_layout(tok, table, tmp_path):
    digit_tok = [tok.convert_tokens_to_ids("1"), tok.convert_tokens_to_ids("2")]
    comma = tok.convert_tokens_to_ids(",")
    row = digit_tok + [comma]
    head = [BOS] + tok.encode("t.csv\n", add_special_tokens=False)
    csv = head + (row * 400)[: SEQ * 40 - len(head)]
    rng = np.random.default_rng(0)
    code = [BOS] + tok.encode("c.py\n", add_special_tokens=False)
    code += rng.integers(4, 256, SEQ * 40 - len(code)).tolist()
    val = _write_bin(tmp_path / "v.bin", csv + code)
    batches = evl.load_val_slice(val, seq_len=SEQ, batch_size=1, eval_batch_size=1, val_tokens=10**6, max_batches=None)
    attr = evl.build_attribution(batches, table, BOS, _decode(tok), digit_table=evl.digit_token_table(tok, VOCAB))
    fam = {attr.doc_paths[k]: attr.doc_family[k] for k in range(1, len(attr.doc_paths))}
    assert fam == {"t.csv": "data_table/numeric", "c.py": "normal"}


def test_cli_output_has_clean_family_and_largest_doc_sections(tok, tmp_path):
    val, _ = _row_doc_slice(tok, tmp_path)
    a = _export(tmp_path, "ckpt_a", 31)
    out = tmp_path / "res.json"
    rc = evl.main(["--checkpoint", str(a), "--val", str(val), "--seq-len", str(SEQ), "--hex-token", "a",
                   "--hex-threshold", "0.2", "--top-docs", "3", "--out", str(out)])
    assert rc == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["clean_filter"]["threshold"] == 0.2 and d["clean_filter"]["hex_token_id"] == tok.get_vocab()["a"]
    assert isinstance(d["clean_filter"]["excluded"], list)
    c = d["checkpoints"][0]
    assert len(c["largest_docs"]) == 3 and set(c["per_family"]) <= set(evl.FAMILY_NAMES)
    assert c["overall_clean"]["excluded_docs"] == len(d["clean_filter"]["excluded"])
    assert d["composition_family"]


# --------------------------------------------------------------------------------------
# review cycle 1: language table, per-language clean figure and dominance, verify exit, cleanup
# --------------------------------------------------------------------------------------
def _upstream():
    import importlib.util

    factory = ROOT / "orrery-zero" / "factory"
    sys.path.insert(0, str(factory))
    try:
        spec = importlib.util.spec_from_file_location("fetch_multilang_corpus_under_test", factory / "fetch_multilang_corpus.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(factory))
    return mod


def test_extension_table_matches_the_upstream_corpus_table():
    up = _upstream()
    expect = {e: up.GITHUB_LANG_MAP[l] for e, l in up.GITHUB_EXT_TO_LANG.items() if l in up.GITHUB_LANG_MAP}
    assert evl._UPSTREAM_EXT == expect
    for ext, lang in expect.items():
        assert evl.language_of_path("x/f" + ext) == lang, ext
    # upstream's non-dotted suffix rules (its _GITHUB_SUFFIX_RULES minus the dotted extensions)
    upstream_suffixes = {ext: up.GITHUB_LANG_MAP[lang] for ext, lang in up._GITHUB_SUFFIX_RULES if not ext.startswith(".")}
    assert evl._UPSTREAM_SUFFIX == upstream_suffixes == {"Dockerfile": "dockerfile", "Makefile": "makefile"}
    for suffix, lang in evl._UPSTREAM_SUFFIX.items():
        assert evl.language_of_path("a/prod." + suffix) == lang
    for lang in set(evl._EXTRA_EXT.values()):
        assert lang in up.CANONICAL_LANGS


@pytest.mark.parametrize("path,lang", [
    ("a/x.C", "cpp"), ("a/x.H", "cpp"), ("a/x.c", "c"), ("a/x.h", "c"), ("a/x.phpt", "php"), ("a/x.php3", "php"),
    ("a/x.php5", "php"), ("a/x.phps", "php"), ("a/run.command", "shell"), ("dypgen/OMakefile", "makefile"),
    ("a/prod.Dockerfile", "dockerfile"), ("a/V.cshtml", "other"), ("a/x.gemspec", "other"), ("a/x.PHP", "php"),
])
def test_language_of_path_review_cases(path, lang):
    assert evl.language_of_path(path) == lang


def test_per_language_clean_figure_and_largest_document_share(tok, table, tmp_path):
    docs = [_doc_with(tok, "a.py", 1, 0, HEX_ID), _doc_with(tok, "icons_rc.py", 2, 20, HEX_ID), _doc_with(tok, "b.rs", 3, 0, HEX_ID)]
    batches, attr = _attr_for(tok, table, tmp_path, docs)
    model = _model(4)
    res = evl.result_for("m", {}, attr, evl.score_model(model, attr, CPU))
    py = res["per_language"]["python"]
    assert py["tokens"] == 2 * (SEQ - 1) and py["clean"]["tokens"] == SEQ - 1 and py["clean"]["docs"] == 1
    tr = train_lm.evaluate_val(model, [torch.tensor([docs[0]])], CPU, with_raw=True, byte_table=table)
    assert py["clean"]["bpb"] == pytest.approx(tr["val_bpb"], rel=1e-5)
    assert py["bpb"] != pytest.approx(py["clean"]["bpb"], rel=1e-6)
    big = py["largest_doc"]
    assert big["tokens"] == SEQ - 1 and big["token_share"] == pytest.approx(0.5)
    assert 0.0 < big["nll_share"] < 1.0
    rs = res["per_language"]["rust"]
    assert rs["largest_doc"]["path"] == "b.rs" and rs["largest_doc"]["token_share"] == 1.0
    assert rs["clean"]["bpb"] == pytest.approx(rs["bpb"], rel=1e-12)


def test_verify_failures_flags_a_trainer_mismatch():
    ok = {"label": "ok", "trainer_check": {"tokens_match": True, "bytes_match": True, "rel_diff": 1e-7}}
    off = {"label": "off", "trainer_check": {"tokens_match": True, "bytes_match": True, "rel_diff": 1e-2}}
    cnt = {"label": "cnt", "trainer_check": {"tokens_match": True, "bytes_match": False, "rel_diff": 0.0}}
    assert evl.verify_failures([ok, off, cnt, {"label": "none"}]) == ["off", "cnt"]


def test_cli_exits_3_when_the_trainer_check_disagrees(tok, tmp_path, monkeypatch):
    val, _ = _row_doc_slice(tok, tmp_path)
    a = _export(tmp_path, "ckpt_a", 41)
    real = train_lm.evaluate_val

    def skewed(*args, **kwargs):
        r = real(*args, **kwargs)
        r["val_bpb"] = r["val_bpb"] * 1.01
        return r

    monkeypatch.setattr(train_lm, "evaluate_val", skewed)
    out = tmp_path / "r.json"
    rc = evl.main(["--checkpoint", str(a), "--val", str(val), "--seq-len", str(SEQ), "--verify-trainer", "--out", str(out)])
    assert rc == 3 and out.is_file()


def test_main_does_not_touch_cuda_visible_devices(tok, tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    val, _ = _row_doc_slice(tok, tmp_path)
    evl.main(["--composition-only", "--val", str(val), "--tokenizer-dir", str(tiny_tokenizer_dir()), "--seq-len", str(SEQ),
              "--out", str(tmp_path / "c.json")])
    import os
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_averaged_dir_is_deleted_and_a_failed_cleanup_is_loud(tok, tmp_path, capsys, monkeypatch):
    a = _export(tmp_path, "ckpt_a", 51)
    with evl._averaged_dir([str(a), str(a)]) as tmp:
        assert (Path(tmp) / "model.safetensors").is_file()
    assert not Path(tmp).parent.exists()

    def boom(path, *args, **kwargs):
        raise PermissionError("locked by another process")

    monkeypatch.setattr(evl.shutil, "rmtree", boom)
    with evl._averaged_dir([str(a), str(a)]) as tmp2:
        pass
    holder = str(Path(tmp2).parent)
    err = capsys.readouterr().err
    assert "WARNING" in err and holder in err and "locked by another process" in err
    monkeypatch.undo()
    evl._remove_tree(holder)
    assert not Path(holder).exists()


def test_checkpoint_label_uses_the_export_name_for_a_generic_hf_leaf():
    assert evl.checkpoint_label("/runs/exports/1b-stage-5.33B-cloud/hf") == "1b-stage-5.33B-cloud"
    assert evl.checkpoint_label("/runs/exports/ckpt_a") == "ckpt_a"
    assert evl.checkpoint_label("hf") == "hf"
    assert evl.checkpoint_label("/runs/exports/stage-2/HF") == "stage-2"  # case does not make it a name
    assert evl.checkpoint_label("/runs/exports/stage-2/Hf") == "stage-2"


def test_cli_labels_an_hf_export_by_its_parent_folder(tok, tmp_path):
    val, _ = _row_doc_slice(tok, tmp_path)
    exp = _export(tmp_path, "stage-1.00B/hf", 61)
    out = tmp_path / "r.json"
    assert evl.main(["--checkpoint", str(exp), "--val", str(val), "--seq-len", str(SEQ), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["checkpoints"][0]["label"] == "stage-1.00B"
