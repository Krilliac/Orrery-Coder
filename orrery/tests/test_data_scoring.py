"""build_holdout.py and score_docs.py: holdout disjointness, encoding identity, determinism, scoring equality.

CPU-only, synthetic parquet corpus, the tiny fixture tokenizer, a randomly initialised tiny Orrery.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.build_holdout as bh  # noqa: E402
import orrery.score_docs as sd  # noqa: E402
from orrery.checkpointing import save_training_state  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.data_pipeline import (  # noqa: E402
    PinnedShardLoader,
    _iter_encoded_docs,
    describe_data_files,
    encode_literal_batch,
    load_val_tokens,
    prepare_shards,
    resolve_data_files,
    verify_manifest,
)
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402
from orrery.tests.test_training_fixes import _prose_docs  # noqa: E402
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir  # noqa: E402
from orrery.train_lm import computation_config  # noqa: E402

N_FILES, N_GROUPS_PER_FILE, GROUP_ROWS = 3, 6, 5
N_DOCS = N_FILES * N_GROUPS_PER_FILE * GROUP_ROWS
TOK_GROUPS = [[0, 1], [1, 4], [2, 2]]


def _write_corpus(directory: Path) -> list[dict]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    directory.mkdir(parents=True)
    docs = _prose_docs(N_DOCS)
    docs[7]["text"] = ""  # an empty document: dropped from shards, kept as a raw row
    docs[40]["text"] = docs[41]["text"] = ""  # empty documents inside train row groups
    docs[12]["text"] += " literal <eos> and <bos> and <|im_start|> inside text"
    per_file = N_DOCS // N_FILES
    for i in range(N_FILES):
        rows = range(i * per_file, (i + 1) * per_file)
        table = pa.table(
            {
                "text": [docs[r]["text"] for r in rows],
                "id": [f"<urn:uuid:{r:08d}>" for r in rows],
                "url": [f"http://host{r % 4}.example.com/p/{r}" for r in rows],
                "score": [2.5 + (r % 3) * 0.5 for r in rows],
                "int_score": [3 + (r % 2) for r in rows],
                "language_score": [0.9 for _ in rows],
            }
        )
        pq.write_table(table, directory / f"{i:03d}_00000.parquet", row_group_size=GROUP_ROWS)
    return docs


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Corpus, a tokenizer dir whose build record lists TOK_GROUPS, and a real prepare_shards manifest."""
    tmp = tmp_path_factory.mktemp("scoring")
    docs = _write_corpus(tmp / "corpus")
    tok_dir = tmp / "tok"
    shutil.copytree(tiny_tokenizer_dir(), tok_dir)
    files = resolve_data_files(tmp / "corpus")
    (tok_dir / "tokenizer_build.json").write_text(
        json.dumps(
            {
                "dataset": "synthetic/unit-test",
                "dataset_config": "v1",
                "split": "train",
                "data_files": describe_data_files(files),
                "text_field": "text",
                "sample_layout": "row_groups",
                "docs_consumed": None,
                "sample_seed": 1337,
                "row_groups": TOK_GROUPS,
            }
        ),
        encoding="utf-8",
    )
    shards = tmp / "shards"
    manifest = prepare_shards(
        out_dir=shards, tokenizer_dir=tok_dir, dataset="synthetic/unit-test", config="v1", data_files=tmp / "corpus",
        val_tokens=400, train_tokens=4000, shard_tokens=1500, shuffle_seed=7,
    )
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
    return {"tmp": tmp, "corpus": tmp / "corpus", "tok": tok_dir, "shards": shards, "manifest": manifest,
            "docs": docs, "tokenizer": tokenizer, "files": files}


def _tree_hashes(directory: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.iterdir())}


def _build(world, name: str, **kw):
    out = world["tmp"] / name
    manifest = bh.build_holdout(
        world["shards"] / "manifest.json", world["corpus"], world["tok"], out, shard_tokens=kw.pop("shard_tokens", 300), **kw
    )
    return out, manifest


def test_split_precondition(world):
    split = world["manifest"]["row_group_split"]
    assert sorted(split["tokenizer"]) == sorted(TOK_GROUPS) and split["val"]


def test_holdout_is_exactly_tokenizer_groups_and_disjoint(world):
    manifest = world["manifest"]
    groups = bh.holdout_row_groups(manifest, world["tok"], world["files"])
    assert groups == sorted(tuple(g) for g in TOK_GROUPS)
    sets = bh.source_row_group_sets(manifest, world["files"])
    assert not (set(groups) & sets["val"]) and not (set(groups) & sets["train"])


def test_overlap_with_val_fires(world):
    bad = copy.deepcopy(world["manifest"])
    bad["row_group_split"]["val"].append(list(TOK_GROUPS[0]))
    with pytest.raises(ValueError, match="overlap"):
        bh.holdout_row_groups(bad, world["tok"], world["files"])


def test_overlap_with_train_fires(world):
    bad = copy.deepcopy(world["manifest"])
    gone = list(TOK_GROUPS[1])
    bad["row_group_split"]["excluded_from_train"] = [g for g in bad["row_group_split"]["excluded_from_train"] if g != gone]
    with pytest.raises(ValueError, match="overlap"):
        bh.holdout_row_groups(bad, world["tok"], world["files"])


def test_manifest_vs_tokenizer_build_mismatch_fires(world):
    bad = copy.deepcopy(world["manifest"])
    bad["row_group_split"]["tokenizer"] = bad["row_group_split"]["tokenizer"][:-1]
    with pytest.raises(ValueError, match="differs from tokenizer_build.json"):
        bh.holdout_row_groups(bad, world["tok"], world["files"])


def test_encoding_identical_to_prepare_shards(world):
    tok = world["tokenizer"]
    texts = [d["text"] for d in world["docs"][:20]]
    mine = bh.encode_row_group(tok, texts, batch_size=3)
    rows = iter({"text": t} for t in texts)
    theirs = [ids for _, ids in _iter_encoded_docs(rows, 0, tok, "text", lambda: 512)]
    assert mine == theirs and mine[7] is None
    literal = encode_literal_batch(tok, [world["docs"][12]["text"]])[0]
    assert mine[12] == literal
    assert not ({tok.bos_token_id, tok.eos_token_id} & set(mine[12])), "literal <eos>/<bos> text must stay data"


def test_holdout_content_matches_independent_encoding(world):
    out, manifest = _build(world, "hold_content")
    tok = world["tokenizer"]
    import pyarrow.parquet as pq

    table = pq.read_table(out / "holdout_docs.parquet").to_pylist()
    bos, eos = tok.bos_token_id, tok.eos_token_id
    expected_rows = []
    for f, g in sorted(tuple(x) for x in TOK_GROUPS):
        for r in range(GROUP_ROWS):
            doc = f * (N_DOCS // N_FILES) + g * GROUP_ROWS + r
            if world["docs"][doc]["text"]:
                expected_rows.append((f, g, r, doc))
    assert [(t["file_index"], t["row_group"], t["row_in_group"]) for t in table] == [e[:3] for e in expected_rows]
    shard_arrays = {t["shard"]: np.fromfile(out / t["shard"], dtype="<u2") for t in table}
    for t, (_f, _g, _r, doc) in zip(table, expected_rows):
        ids = encode_literal_batch(tok, [world["docs"][doc]["text"]])[0]
        got = shard_arrays[t["shard"]][t["token_offset"] : t["token_offset"] + t["n_tokens"]].tolist()
        assert got == [bos, *ids, eos]
        assert t["id"] == f"<urn:uuid:{doc:08d}>" and t["url"].endswith(f"/p/{doc}")
    assert manifest["holdout"]["empty_docs_dropped"] == 1
    assert len(manifest["shards"]["train_shards"]) > 1, "the test must cover several shards"
    assert sum(len(a) for a in shard_arrays.values()) == manifest["token_counts"]["train"]


def test_holdout_manifest_is_accepted_by_loader_unchanged(world):
    out, manifest = _build(world, "hold_loader")
    verify_manifest(out / "manifest.json", world["tok"])
    assert manifest["row_group_split"]["train_row_groups"] == sorted(list(g) for g in TOK_GROUPS)
    assert manifest["holdout"]["subset"] is False
    # val.bin is a distinct byte copy of the corpus validation shard.
    assert (out / "val.bin").read_bytes() == (world["shards"] / "val.bin").read_bytes()
    assert not (out / "val.bin").samefile(world["shards"] / "val.bin"), "val.bin must be a copy, not a link"
    val_a = load_val_tokens(out / "val.bin", 64, 4, 256)
    val_b = load_val_tokens(world["shards"] / "val.bin", 64, 4, 256)
    assert all(torch.equal(a, b) for a, b in zip(val_a, val_b))
    shard_paths = [out / r["filename"] for r in manifest["shards"]["train_shards"]]
    loader = PinnedShardLoader(shard_paths, seq_len=16, batch_size=2, pin_memory=False)
    x, y = loader.next_batch("cpu")
    assert tuple(x.shape) == (2, 16) and tuple(y.shape) == (2, 16)


def test_holdout_is_deterministic(world):
    a, _ = _build(world, "hold_a")
    b, _ = _build(world, "hold_b")
    ha, hb = _tree_hashes(a), _tree_hashes(b)
    # tokenizer_dir / source paths are identical between runs; the output directory is not recorded.
    assert ha == hb and "manifest.json" in ha and "holdout_docs.parquet" in ha


def test_holdout_subset_run(world):
    out, manifest = _build(world, "hold_subset", max_row_groups=1)
    assert manifest["holdout"]["subset"] is True and manifest["holdout"]["num_row_groups_used"] == 1
    verify_manifest(out / "manifest.json", world["tok"])


# ----------------------------------------------------------------------------------------------- scoring


def _tiny_state(world, path: Path, seed: int, manifest_path: Path | None = None, loader=None, tokens_seen: int = 0,
                seq_len: int = 256, max_pos: int = 256):
    """Save a tiny random Orrery as a training state; returns ``(path, the original in-memory model)``."""
    torch.manual_seed(seed)
    tok = world["tokenizer"]
    cfg = OrreryConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_prelude_layers=0,
        num_trunk_layers=2, num_coda_layers=0, num_attention_heads=4, num_key_value_heads=2,
        prelude_layer_types=[], trunk_layer_types=["gqa"] * 2, coda_layer_types=[], use_engram=False,
        num_experts=1, use_chunked_ce=True, max_position_embeddings=max_pos,
        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
    )
    model = OrreryForCausalLM(cfg)
    with torch.no_grad():  # a random init has near-uniform logits; spread them so equality is a real test
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    model.eval()
    save_training_state(
        path, model, None, 0, tokens_seen, loader, world["tok"], manifest_path or (world["shards"] / "manifest.json"),
        extra={"run_config": {"model_config": computation_config(cfg), "seq_len": seq_len, "seed": 1}},
    )
    return path, model


def _tamper(path: Path, **changes) -> Path:
    from orrery.checkpointing import load_state_file

    state = load_state_file(path)
    state.update(changes)
    out = path.with_name(path.stem + "_tampered.pt")
    torch.save(state, out)
    return out


def _ce_sum(model, window, first) -> tuple[float, int]:
    x = torch.tensor([list(map(int, window))], dtype=torch.long)
    with torch.no_grad():
        lg = model(input_ids=x, return_logits=True).logits.float()
    ce = F.cross_entropy(lg[0, first - 1 : -1], x[0, first:], reduction="sum").item()
    return ce, x.size(1) - first


def _direct_mean_nll(model, seq) -> float:
    """Unbatched reference: one sequence, one forward, no padding (sequence must fit the context)."""
    ce, n = _ce_sum(model, seq, 1)
    return ce / n


def _direct_windowed_mean_nll(model, seq, seq_len) -> float:
    """Unbatched reference for the half-overlap window policy, written without window_spans."""
    half = seq_len // 2
    total, n = _ce_sum(model, seq[:seq_len], 1)
    end = min(len(seq), seq_len)
    while end < len(seq):
        window = seq[end - half : end - half + seq_len]
        ce, k = _ce_sum(model, window, half)
        total, n, end = total + ce, n + k, end - half + len(window)
    return total / n


@pytest.fixture(scope="module")
def tiny_scoring(world):
    path, orig = _tiny_state(world, world["tmp"] / "tiny_a.pt", seed=1)
    model = sd.load_scoring_model(path, "cpu")
    groups = sd.sample_train_row_groups(world["manifest"], world["files"], 4, seed=3)
    seqs, meta = sd.read_documents(world["files"], groups, world["tokenizer"])
    return {"path": path, "orig": orig, "model": model, "seqs": seqs, "meta": meta, "groups": groups}


def test_sequences_are_numpy_arrays(tiny_scoring):
    assert all(isinstance(s, np.ndarray) and s.dtype == np.int32 for s in tiny_scoring["seqs"])


def test_reloaded_model_equals_original(tiny_scoring):
    x = torch.tensor([list(map(int, tiny_scoring["seqs"][0]))])
    with torch.no_grad():
        a = tiny_scoring["orig"](input_ids=x, return_logits=True).logits
        b = tiny_scoring["model"](input_ids=x, return_logits=True).logits
    assert torch.equal(a, b)


def test_sample_never_touches_tokenizer_or_val_and_is_deterministic(world):
    sets = bh.source_row_group_sets(world["manifest"], world["files"])
    forbidden = sets["tokenizer"] | sets["val"]
    for seed in range(8):
        g = sd.sample_train_row_groups(world["manifest"], world["files"], 5, seed)
        assert not (set(g) & forbidden) and len(set(g)) == 5 and g == sorted(g)
        assert g == sd.sample_train_row_groups(world["manifest"], world["files"], 5, seed)
    assert sd.sample_train_row_groups(world["manifest"], world["files"], 5, 0) != sd.sample_train_row_groups(
        world["manifest"], world["files"], 5, 1
    )
    with pytest.raises(ValueError):
        sd.sample_train_row_groups(world["manifest"], world["files"], 10_000, 0)


@pytest.mark.parametrize("length,seq_len", [(2, 4), (4, 4), (5, 4), (10, 4), (11, 5), (37, 8), (100, 16), (3, 2), (9, 2)])
def test_window_spans_count_every_target_once(length, seq_len):
    spans = sd.window_spans(length, seq_len)
    counted = np.zeros(length, dtype=int)
    half = seq_len // 2
    for k, (start, end, first) in enumerate(spans):
        assert 0 <= start < end <= length and end - start <= seq_len
        assert first == (1 if k == 0 else half)
        if k:
            assert first < end - start and start == spans[k - 1][1] - half, "later windows carry seq_len//2 tokens of context"
        counted[start + first : end] += 1
    assert (counted[1:] == 1).all() and counted[0] == 0


def test_score_matches_direct_unbatched(world, tiny_scoring):
    orig, seqs = tiny_scoring["orig"], tiny_scoring["seqs"]
    assert len(seqs) > 10 and len({len(s) for s in seqs}) > 3
    nll, count, stats = sd.score_sequences(
        tiny_scoring["model"], seqs, seq_len=256, max_batch_tokens=700, pad_token_id=world["tokenizer"].pad_token_id
    )
    assert stats["tokens_per_s"] > 0
    for i, s in enumerate(seqs):
        assert len(s) <= 256 and count[i] == len(s) - 1
        assert nll[i] / count[i] == pytest.approx(_direct_mean_nll(orig, s), abs=1e-4)
    nll2, _, _ = sd.score_sequences(tiny_scoring["model"], seqs, seq_len=256, max_batch_tokens=256, pad_token_id=0)
    assert np.allclose(nll, nll2, atol=1e-3)


def test_windowing_matches_direct(world, tiny_scoring):
    orig = tiny_scoring["orig"]
    long_seqs = [s for s in tiny_scoring["seqs"] if len(s) >= 40][:4]
    assert long_seqs
    for seq_len in (16, 15):
        nll, count, _ = sd.score_sequences(tiny_scoring["model"], long_seqs, seq_len=seq_len, max_batch_tokens=64, pad_token_id=0)
        for i, s in enumerate(long_seqs):
            assert count[i] == len(s) - 1
            assert nll[i] / count[i] == pytest.approx(_direct_windowed_mean_nll(orig, s, seq_len), abs=1e-4)


def test_padding_never_contributes(world, tiny_scoring):
    model, seqs = tiny_scoring["model"], tiny_scoring["seqs"][:12]
    base, _, _ = sd.score_sequences(model, seqs, seq_len=256, max_batch_tokens=2048, pad_token_id=0)
    for pad in (1, 5, world["tokenizer"].eos_token_id, len(world["tokenizer"]) - 1):
        other, _, _ = sd.score_sequences(model, seqs, seq_len=256, max_batch_tokens=2048, pad_token_id=pad)
        assert np.allclose(base, other, atol=1e-4), f"pad id {pad} changed the loss"
    logits = torch.randn(2, 6, 11)
    tokens = torch.randint(0, 11, (2, 6))
    full = sd._window_nll(logits, tokens, torch.tensor([6, 6]))
    short = sd._window_nll(logits, tokens, torch.tensor([6, 3]))
    assert torch.allclose(full[0], short[0])
    assert torch.allclose(short[1], F.cross_entropy(logits[1, :2], tokens[1, 1:3], reduction="sum"), atol=1e-5)
    ctx = sd._window_nll(logits, tokens, torch.tensor([6, 6]), torch.tensor([1, 4]))  # context-only targets are masked
    assert torch.allclose(ctx[1], F.cross_entropy(logits[1, 3:5], tokens[1, 4:6], reduction="sum"), atol=1e-5)


def test_bfloat16_uses_autocast_over_float32_weights(world, tiny_scoring):
    model, seqs = tiny_scoring["model"], tiny_scoring["seqs"][:6]
    assert all(p.dtype == torch.float32 for p in model.parameters())
    a, _, _ = sd.score_sequences(model, seqs, seq_len=256, max_batch_tokens=2048, pad_token_id=0)
    b, _, _ = sd.score_sequences(model, seqs, seq_len=256, max_batch_tokens=2048, pad_token_id=0, dtype=torch.bfloat16)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert not np.array_equal(a, b), "autocast did not change the arithmetic"
    assert np.allclose(a, b, rtol=0.05)


def test_score_documents_end_to_end_with_reducible_column(world, tiny_scoring):
    other, _ = _tiny_state(world, world["tmp"] / "tiny_b.pt", seed=2)
    cols, stats = sd.score_documents(
        [("learner", tiny_scoring["path"]), ("ref", other)], tiny_scoring["seqs"], tiny_scoring["meta"],
        pad_token_id=0, vocab_size=len(world["tokenizer"]), device="cpu", dtype=torch.float32, seq_len=64,
        max_batch_tokens=512, learner="learner", reference="ref",
    )
    n = len(tiny_scoring["seqs"])
    for key in ("id", "url_host", "score", "int_score", "language_score", "n_tokens", "file_index", "row_group",
                "n_windows", "nll_learner", "nll_ref", "reducible_learner_minus_ref"):
        assert len(cols[key]) == n, key
    assert max(cols["n_windows"]) > 1
    assert np.allclose(np.array(cols["nll_learner"]) - np.array(cols["nll_ref"]), cols["reducible_learner_minus_ref"])
    assert cols["url_host"][0].endswith(".example.com") and set(stats) == {"learner", "ref"}


# ---------------------------------------------------------------------------------------- leakage guards


def _hold(world):
    out, manifest = _build(world, "hold_guard")
    return out / "manifest.json", manifest


def test_guard_holdout_manifest_as_main_is_refused(world):
    path, hold = _hold(world)
    with pytest.raises(ValueError, match="has a 'holdout' key"):
        sd.check_corpus(hold, path, world["files"], world["tok"])


def test_guard_data_files_must_match_manifest(world):
    bad = copy.deepcopy(world["manifest"])
    bad["data_files"][0]["num_rows"] += 1
    with pytest.raises(ValueError, match="do not match the manifest's data_files"):
        sd.check_corpus(bad, "m.json", world["files"], world["tok"])
    bad = copy.deepcopy(world["manifest"])
    bad["data_files"].reverse()
    with pytest.raises(ValueError, match="do not match the manifest's data_files"):
        sd.check_corpus(bad, "m.json", world["files"], world["tok"])
    assert sd.check_corpus(world["manifest"], "m.json", world["files"], world["tok"]) == sorted(tuple(g) for g in TOK_GROUPS)


def test_guard_tokenizer_groups_cross_checked_and_subtracted(world):
    odd = copy.deepcopy(world["manifest"])
    odd["row_group_split"]["tokenizer"] = []
    with pytest.raises(ValueError, match="differs from tokenizer_build.json"):
        sd.check_corpus(odd, "m.json", world["files"], world["tok"])
    # A split that (wrongly) leaves a tokenizer group in train: sampling still never returns it.
    odd = copy.deepcopy(world["manifest"])
    gone = list(TOK_GROUPS[0])
    odd["row_group_split"]["excluded_from_train"] = [g for g in odd["row_group_split"]["excluded_from_train"] if g != gone]
    n_train = len(bh.source_row_group_sets(odd, world["files"])["train"])
    leaky = sd.sample_train_row_groups(odd, world["files"], n_train, 0)
    assert tuple(gone) in leaky
    safe = sd.sample_train_row_groups(odd, world["files"], n_train - 1, 0, exclude=[tuple(g) for g in TOK_GROUPS])
    assert tuple(gone) not in safe


def test_guard_reference_manifest(world):
    path, hold = _hold(world)
    main_sha = sd.compute_file_sha256(world["shards"] / "manifest.json")
    tok_groups = sorted(tuple(g) for g in TOK_GROUPS)
    tok_sha = sd.compute_tokenizer_sha256(world["tok"])
    sd.check_reference_manifest(hold, path, main_sha, tok_groups, tok_sha)
    with pytest.raises(ValueError, match="not a holdout manifest"):
        sd.check_reference_manifest(world["manifest"], "m.json", main_sha, tok_groups, tok_sha)
    with pytest.raises(ValueError, match="was built from a manifest"):
        sd.check_reference_manifest(hold, path, "0" * 64, tok_groups, tok_sha)
    sub = copy.deepcopy(hold)
    sub["holdout"]["subset"] = True
    with pytest.raises(ValueError, match="subset holdout"):
        sd.check_reference_manifest(sub, path, main_sha, tok_groups, tok_sha)
    other = copy.deepcopy(hold)
    other["row_group_split"]["train_row_groups"] = other["row_group_split"]["train_row_groups"][:-1]
    with pytest.raises(ValueError, match="train_row_groups differ"):
        sd.check_reference_manifest(other, path, main_sha, tok_groups, tok_sha)


def test_guard_state_provenance(world, tiny_scoring):
    hpath, _ = _hold(world)
    main_sha = sd.compute_file_sha256(world["shards"] / "manifest.json")
    ref_sha = sd.compute_file_sha256(hpath)
    tok_sha = sd.compute_tokenizer_sha256(world["tok"])
    learner = sd.read_state_info("L", tiny_scoring["path"])
    ref_path, _ = _tiny_state(world, world["tmp"] / "ref_ok.pt", seed=5, manifest_path=hpath)
    ref = sd.read_state_info("R", ref_path)
    ok = dict(reference="R", main_manifest_sha=main_sha, ref_manifest_sha=ref_sha, tokenizer_sha=tok_sha)
    sd.check_provenance([learner, ref], **ok)

    # a learner trained on the holdout manifest (or anything else) is not tied to --manifest
    wrong_path, _ = _tiny_state(world, world["tmp"] / "wrong_manifest.pt", seed=6, manifest_path=hpath)
    wrong = sd.read_state_info("L", wrong_path)
    with pytest.raises(ValueError, match="recorded manifest"):
        sd.check_provenance([wrong, ref], **ok)
    sd.check_provenance([wrong, ref], allow_manifest_mismatch=True, **ok)
    # a reference trained on the main corpus is refused, and the override does not cover it
    ref_bad = sd.read_state_info("R", tiny_scoring["path"])
    with pytest.raises(ValueError, match="recorded manifest"):
        sd.check_provenance([learner, ref_bad], allow_manifest_mismatch=True, **ok)
    # tokenizer digest
    tam = sd.read_state_info("L", _tamper(tiny_scoring["path"], tokenizer_sha256="f" * 64))
    with pytest.raises(ValueError, match="trained with tokenizer"):
        sd.check_provenance([tam, ref], **ok)


def test_seq_len_resolution(world, tiny_scoring):
    a = sd.read_state_info("a", tiny_scoring["path"])
    assert sd.resolve_seq_len(None, [a], "a", False) == 256
    assert sd.resolve_seq_len(100, [a], None, False) == 100
    with pytest.raises(ValueError, match="trained_seq_len"):
        sd.resolve_seq_len(512, [a], "a", False)
    short_path, _ = _tiny_state(world, world["tmp"] / "short.pt", seed=7, seq_len=128, max_pos=256)
    b = sd.read_state_info("b", short_path)
    with pytest.raises(ValueError, match="trained_seq_len=128"):
        sd.resolve_seq_len(256, [a, b], "a", True)
    with pytest.raises(ValueError, match="different sequence lengths"):
        sd.resolve_seq_len(100, [a, b], "a", False)
    assert sd.resolve_seq_len(128, [a, b], "a", True) == 128
    small_ctx, _ = _tiny_state(world, world["tmp"] / "smallctx.pt", seed=8, seq_len=128, max_pos=64)
    with pytest.raises(ValueError, match="max_position_embeddings=64"):
        sd.resolve_seq_len(100, [sd.read_state_info("c", small_ctx)], "c", True)


# ------------------------------------------------------------------------------------------ exposure


def _all_shard_tokens(world) -> np.ndarray:
    parts = [np.fromfile(world["shards"] / s["filename"], dtype="<u2") for s in world["manifest"]["shards"]["train_shards"]]
    return np.concatenate(parts)


def test_locate_in_main_stream_matches_shard_bytes(world):
    manifest = world["manifest"]
    train = sorted(bh.source_row_group_sets(manifest, world["files"])["train"])
    seqs, meta = sd.read_documents(world["files"], train, world["tokenizer"])
    assert any(s["raw_docs"] != s["nonempty_docs"] for s in manifest["shards"]["train_shards"]), "need a shard with empty docs"
    where = sd.locate_in_main_stream(manifest, world["files"], world["shards"], meta, seqs)
    stream = _all_shard_tokens(world)
    located = where["pos"] >= 0
    assert located.sum() > 20
    for d in np.flatnonzero(located):
        p = int(where["pos"][d])
        assert stream[p : p + len(seqs[d])].tolist() == seqs[d].tolist()
        assert where["shard"][d] >= 0 and where["offset"][d] >= 0
    assert len(set(where["pos"][located].tolist())) == int(located.sum())
    layout = sd.train_stream_layout(manifest, world["files"])
    end = manifest["doc_ranges"]["train"][1]
    for d in np.flatnonzero(~located):
        assert layout[(meta[d]["file_index"], meta[d]["row_group"])][0] + meta[d]["row_in_group"] >= end


def test_locate_detects_a_wrong_shuffle(world):
    manifest = copy.deepcopy(world["manifest"])
    manifest["shuffle"]["seed"] += 1
    train = sorted(bh.source_row_group_sets(manifest, world["files"])["train"])[:6]
    seqs, meta = sd.read_documents(world["files"], train, world["tokenizer"])
    with pytest.raises(ValueError, match="mapping or shard mismatch"):
        sd.locate_in_main_stream(manifest, world["files"], world["shards"], meta, seqs)


def _consumed_loader(world, batches: int = 4):
    manifest = world["manifest"]
    shard_paths = [world["shards"] / s["filename"] for s in manifest["shards"]["train_shards"]]
    loader = PinnedShardLoader(shard_paths, seq_len=64, batch_size=4, pin_memory=False)
    for _ in range(batches):
        loader.next_batch("cpu")
    return loader


def test_loader_shard_sha_is_the_loaders_formula(world):
    manifest = world["manifest"]
    loader = _consumed_loader(world, 1)
    assert sd.loader_shard_sha256(manifest) == loader.shard_sha256
    assert len(manifest["shards"]["train_shards"]) > 1


def test_exposure_from_loader_state(world):
    manifest = world["manifest"]
    train_tokens = manifest["token_counts"]["train"]
    loader = _consumed_loader(world)
    cursor = loader.cursor
    assert 0 < cursor < train_tokens
    path, _ = _tiny_state(world, world["tmp"] / "with_loader.pt", seed=1, loader=loader, tokens_seen=999_999)
    info = sd.read_state_info("L", path)
    assert info["loader_state"]["cursor"] == cursor

    train = sorted(bh.source_row_group_sets(manifest, world["files"])["train"])
    seqs, meta = sd.read_documents(world["files"], train, world["tokenizer"])
    where = sd.locate_in_main_stream(manifest, world["files"], world["shards"], meta, seqs)
    n_tok = np.array([m["n_tokens"] for m in meta])
    res = sd.exposure(where["pos"], n_tok, info["loader_state"], info["tokens_seen"], train_tokens, sd.loader_shard_sha256(manifest))
    assert res["source"] == "loader_state" and res["reason"] is None
    located = where["pos"] >= 0
    assert (res["seen"] == (located & (where["pos"] < cursor))).all()
    assert res["seen"].any() and (~res["seen"] & located).any()
    assert ((res["fraction"] > 0) == res["seen"]).all() and (res["fraction"][~located] == 0).all()
    assert ((res["fraction"] >= 0) & (res["fraction"] <= 1)).all()


def _ls(**kw):
    base = {"world_size": 1, "worker_rank": 0, "shard_start": 0, "shard_len": 100, "cursor": 40, "epoch": 0,
            "epoch_offset": 0, "shard_sha256": "abc"}
    return {**base, **kw}


def test_exposure_boundary_is_pinned():
    # docs of 10 tokens at positions 20 (ends exactly at the cursor), 30 (straddles), 40 (starts at the cursor), 50, and -1
    pos, n = np.array([20, 35, 40, 50, -1]), np.array([20, 10, 10, 10, 10])
    res = sd.exposure(pos, n, _ls(), 0, 100, "abc")
    assert res["fraction"].tolist() == [1.0, 0.5, 0.0, 0.0, 0.0]
    assert res["seen"].tolist() == [True, True, False, False, False], "pos == cursor must be unseen, a doc ending at the cursor fully seen"


def test_exposure_never_guesses():
    pos, n = np.array([0, 50]), np.array([10, 10])
    ok = sd.exposure(pos, n, _ls(), 0, 100, "abc")
    assert ok["seen"].tolist() == [True, False]
    for state, why in [
        (None, "no loader_state"),
        (_ls(shard_sha256="zzz"), "shard_sha256"),
        (_ls(world_size=2), "single worker"),
        (_ls(worker_rank=1), "single worker"),
        (_ls(shard_start=5), "single worker"),
        (_ls(shard_len=99), "single worker"),
        (_ls(epoch_offset=7), "epoch_offset"),
    ]:
        res = sd.exposure(pos, n, state, 55, 100, "abc")
        assert res["seen"] is None and res["fraction"] is None and why in res["reason"], (state, res["reason"])
    assert sd.exposure(pos, n, _ls(), 0, 100, None)["seen"] is None  # no expected digest to compare with
    # epoch >= 1: everything located was read in full, whatever the cursor
    later = sd.exposure(np.array([-1, 0, 99]), np.array([5, 5, 1]), _ls(epoch=1, epoch_offset=33, cursor=0), 0, 100, "abc")
    assert later["seen"].tolist() == [False, True, True] and later["fraction"].tolist() == [0.0, 1.0, 1.0]
    # a state with no cursor falls back to tokens_seen only when the rest of the geometry is proven
    no_cursor = _ls()
    del no_cursor["cursor"]
    fb = sd.exposure(pos, n, no_cursor, 5, 100, "abc")
    assert fb["source"] == "tokens_seen" and fb["fraction"].tolist() == [0.5, 0.0]
    assert sd.exposure(pos, n, {**no_cursor, "world_size": 2}, 5, 100, "abc")["seen"] is None


# ----------------------------------------------------------------------------------------------- CLI


def _cli_common(world):
    return ["--data-files", str(world["corpus"]), "--manifest", str(world["shards"] / "manifest.json"),
            "--tokenizer-dir", str(world["tok"])]


def test_cli_main_with_reference_exposure_and_provenance(world, tiny_scoring, capsys):
    hpath, _ = _hold(world)
    ref_path, _ = _tiny_state(world, world["tmp"] / "cli_ref.pt", seed=9, manifest_path=hpath)
    out = world["tmp"] / "cli_scores.parquet"
    rc = sd.main(_cli_common(world) + [
        "--sample-row-groups", "4", "--seed", "1", "--docs-limit", "12",
        "--model", f"L={tiny_scoring['path']}", "--model", f"R={ref_path}", "--learner", "L", "--reference", "R",
        "--reference-manifest", str(hpath), "--seq-len", "64", "--max-batch-tokens", "256", "--out", str(out),
    ])
    assert rc == 0
    import pyarrow.parquet as pq

    table = pq.read_table(out)
    names = set(table.schema.names)
    assert table.num_rows == 12
    assert {"nll_L", "nll_R", "reducible_L_minus_R", "n_windows", "main_shard", "main_shard_offset", "main_stream_pos", "seen_by_L"} <= names
    assert "seen_by_R" not in names
    meta = json.loads(table.schema.metadata[sd.PROVENANCE_KEY])
    assert meta["seq_len"] == 64 and meta["window_policy"] == sd.WINDOW_POLICY and meta["dtype"] == "float32"
    assert meta["manifest_sha256"] == sd.compute_file_sha256(world["shards"] / "manifest.json")
    assert meta["reference_manifest_sha256"] == sd.compute_file_sha256(hpath)
    assert meta["tokenizer_sha256"] == sd.compute_tokenizer_sha256(world["tok"]) and meta["sample_seed"] == 1
    assert {m["name"] for m in meta["models"]} == {"L", "R"} and all(len(m["state_sha256"]) == 64 for m in meta["models"])
    assert "code_commit" in meta
    # the learner state has no loader state: its exposure columns are null, with the reason recorded
    assert table.column("seen_by_L").null_count == 12 and table.column("seen_fraction_L").null_count == 12
    assert meta["exposure"]["L"]["source"] is None and "loader_state_dict" in meta["exposure"]["L"]["reason"]
    assert meta["sample_row_groups"] == [list(g) for g in sorted({(r["file_index"], r["row_group"]) for r in table.to_pylist()})]
    assert len(meta["sample_row_groups"]) == 3 and len(meta["sampled_row_groups"]) == 4, "--docs-limit 12 reads 3 of 4 groups"
    assert "tokens/s" in capsys.readouterr().out


def test_cli_default_seq_len_and_refusals(world, tiny_scoring):
    out = world["tmp"] / "cli_default.parquet"
    sd.main(_cli_common(world) + ["--sample-row-groups", "1", "--docs-limit", "3", "--model", f"m={tiny_scoring['path']}",
                                  "--no-exposure", "--out", str(out)])
    import pyarrow.parquet as pq

    t = pq.read_table(out)
    assert json.loads(t.schema.metadata[sd.PROVENANCE_KEY])["seq_len"] == 256 and "main_shard" not in t.schema.names
    common = _cli_common(world) + ["--out", str(out)]
    with pytest.raises(SystemExit):  # two models without learner/reference
        sd.main(common + ["--model", f"a={tiny_scoring['path']}", "--model", f"b={tiny_scoring['path']}"])
    with pytest.raises(SystemExit):  # reference without its manifest
        sd.main(common + ["--model", f"a={tiny_scoring['path']}", "--model", f"b={tiny_scoring['path']}",
                          "--learner", "a", "--reference", "b"])
    with pytest.raises(ValueError, match="trained_seq_len"):
        sd.main(common + ["--model", f"a={tiny_scoring['path']}", "--seq-len", "512"])
    hpath, _ = _hold(world)
    with pytest.raises(ValueError, match="has a 'holdout' key"):  # holdout manifest as --manifest
        sd.main(["--data-files", str(world["corpus"]), "--manifest", str(hpath), "--tokenizer-dir", str(world["tok"]),
                 "--model", f"a={tiny_scoring['path']}", "--out", str(out)])
    wrong_path, _ = _tiny_state(world, world["tmp"] / "cli_wrong.pt", seed=3, manifest_path=hpath)
    with pytest.raises(ValueError, match="recorded manifest"):
        sd.main(common + ["--model", f"a={wrong_path}"])


def test_cli_exposure_with_loader_and_mismatch_nulls(world):
    loader = _consumed_loader(world)
    seen_path, _ = _tiny_state(world, world["tmp"] / "cli_loader.pt", seed=1, loader=loader)
    hpath, _ = _hold(world)
    other_path, _ = _tiny_state(world, world["tmp"] / "cli_other_manifest.pt", seed=2, manifest_path=hpath, loader=loader)
    out = world["tmp"] / "cli_exposure.parquet"
    import pyarrow.parquet as pq

    args = _cli_common(world) + ["--sample-row-groups", "6", "--seed", "2", "--docs-limit", "25", "--max-batch-tokens", "256",
                                 "--out", str(out), "--model", f"A={seen_path}", "--seq-len", "64"]
    sd.main(args)
    t = pq.read_table(out)
    meta = json.loads(t.schema.metadata[sd.PROVENANCE_KEY])
    # A is tied to --manifest and has a matching loader state: real values; B recorded another manifest: null
    assert meta["exposure"]["A"] == {"source": "loader_state", "reason": None}
    assert t.column("seen_by_A").null_count == 0 and t.column("seen_fraction_A").null_count == 0
    cursor = loader.cursor
    pos = np.array(t.column("main_stream_pos").to_pylist())
    n = np.array(t.column("n_tokens").to_pylist())
    expect = np.where(pos >= 0, np.clip(cursor - pos, 0, n) / n, 0.0)
    assert np.allclose(t.column("seen_fraction_A").to_pylist(), expect)
    out_b = world["tmp"] / "cli_exposure_b.parquet"
    sd.main(_cli_common(world) + ["--sample-row-groups", "2", "--docs-limit", "5", "--model", f"B={other_path}",
                                  "--allow-manifest-mismatch", "--out", str(out_b), "--seq-len", "64"])
    tb = pq.read_table(out_b)
    mb = json.loads(tb.schema.metadata[sd.PROVENANCE_KEY])
    assert tb.column("seen_by_B").null_count == tb.num_rows and "different manifest" in mb["exposure"]["B"]["reason"]
    assert tb.column("seen_fraction_B").null_count == tb.num_rows
    # a loader state whose shard digest differs from the manifest's shards: null, not computed
    bad_loader_state = {**loader.state_dict(), "shard_sha256": "0" * 64}
    bad = _tamper(seen_path, loader_state_dict=bad_loader_state)
    sd.main(_cli_common(world) + ["--sample-row-groups", "2", "--docs-limit", "5", "--model", f"A={bad}",
                                  "--out", str(out), "--seq-len", "64"])
    t2 = pq.read_table(out)
    meta2 = json.loads(t2.schema.metadata[sd.PROVENANCE_KEY])
    assert t2.column("seen_by_A").null_count == t2.num_rows and "shard_sha256" in meta2["exposure"]["A"]["reason"]


def test_parse_model_args():
    assert sd.parse_model_args(["a=/x/y.pt"]) == [("a", Path("/x/y.pt"))]
    for bad in ("nopath", "=p", "a b=p", "a="):
        with pytest.raises(ValueError):
            sd.parse_model_args([bad])
    with pytest.raises(ValueError):
        sd.parse_model_args(["a=p", "a=q"])
