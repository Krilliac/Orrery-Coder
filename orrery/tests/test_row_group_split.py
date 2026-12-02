"""Local parquet source (``--data-files``): tokenizer sample, validation set and training data are
disjoint sets of whole row groups, with the tokenizer and validation groups spread over all files.

Review item 6: the tokenizer used to read the head of the first file(s) and validation the documents
right after it, which for a corpus stored in crawl-dump blocks means a few dumps only. CPU-only, synthetic.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.data_pipeline as data_pipeline  # noqa: E402
import orrery.train_lm as train_lm  # noqa: E402
from orrery.data_pipeline import prepare_shards, verify_manifest  # noqa: E402
from orrery.tests.test_review_fixes import _write_parquet_corpus  # noqa: E402
from orrery.tests.test_training_fixes import _legacy_tokenizer_dir, _prose_docs  # noqa: E402

N_DOCS, N_FILES, GROUP_ROWS = 600, 4, 10
PER_FILE = N_DOCS // N_FILES
GROUPS_PER_FILE = PER_FILE // GROUP_ROWS
N_GROUPS = N_FILES * GROUPS_PER_FILE


def _group_of(doc: int) -> tuple[int, int]:
    return doc // PER_FILE, (doc % PER_FILE) // GROUP_ROWS


def _docs_of(groups) -> set[int]:
    out: set[int] = set()
    for f, g in groups:
        first = f * PER_FILE + g * GROUP_ROWS
        out.update(range(first, first + GROUP_ROWS))
    return out


def _position(group) -> int:
    return group[0] * GROUPS_PER_FILE + group[1]


def _max_cyclic_gap(groups) -> int:
    pos = sorted(_position(tuple(g)) for g in groups)
    return max((b - a) % N_GROUPS or N_GROUPS for a, b in zip(pos, pos[1:] + pos[:1]))


def _marker_list(tok: PreTrainedTokenizerFast, shard: Path) -> list[int]:
    text = tok.decode(np.fromfile(shard, dtype=np.uint16).tolist(), skip_special_tokens=True)
    return [int(seg[:5]) for seg in text.split("doc")[1:]]


@pytest.fixture()
def corpus(tmp_path):
    docs = _prose_docs(N_DOCS)
    directory = tmp_path / "corpus"
    _write_parquet_corpus(directory, docs, n_files=N_FILES, row_group_size=GROUP_ROWS)
    return {"dir": directory, "docs": docs, "tmp": tmp_path}


@pytest.fixture()
def group_reads(monkeypatch):
    """Row groups whose text column is read, as ``(file, row_group)`` derived from the first document."""
    reads: list[tuple[int, int]] = []
    real_read = data_pipeline._read_parquet_row_group

    def spy(parquet_file, index, text_field):
        table = real_read(parquet_file, index, text_field)
        first = table.column(0)[0].as_py()
        reads.append(_group_of(int(first[3:8])))
        assert reads[-1][1] == index
        return table

    monkeypatch.setattr(data_pipeline, "_read_parquet_row_group", spy)
    return reads


def _build_tokenizer(corpus, name: str, n_groups: int = 12, seed: int = 1337) -> tuple[Path, dict, int]:
    target = int(sum(len(d["text"].encode("utf-8")) for d in corpus["docs"]) * n_groups / N_GROUPS)
    tok_dir = corpus["tmp"] / name
    train_lm.build_or_load_tokenizer(
        tok_dir, "synthetic/unit-test", "v1", vocab_size=600, sample_bytes=target, data_files=corpus["dir"], seed=seed
    )
    return tok_dir, json.loads((tok_dir / "tokenizer_build.json").read_text(encoding="utf-8")), target


def test_parquet_tokenizer_sample_is_spread_over_all_files(corpus, group_reads):
    tok_dir, build, target = _build_tokenizer(corpus, "tok")
    read = sorted(set(group_reads))
    assert {f for f, _g in read} == set(range(N_FILES)), (
        f"the tokenizer sample must come from every file, read row groups {read}"
    )
    assert len(read) == len(group_reads), "a row group was read twice"
    assert 12 <= len(read) <= 13, f"about 12 of {N_GROUPS} row groups hold the byte target, read {len(read)}"
    assert _max_cyclic_gap(read) <= 2 * math.ceil(N_GROUPS / len(read)), f"sampled row groups are bunched: {read}"

    assert build["sample_layout"] == "row_groups" and build["docs_consumed"] is None
    assert [tuple(g) for g in build["row_groups"]] == read, "tokenizer_build.json must list exactly the groups read"
    assert build["bytes_kept"] >= target and build["rows_read"] <= len(read) * GROUP_ROWS

    # Deterministic from the seed and the file metadata.
    again = _build_tokenizer(corpus, "tok_again")[1]
    assert again["row_groups"] == build["row_groups"] and again["row_group_order"] == build["row_group_order"]
    other = _build_tokenizer(corpus, "tok_seed2", seed=7)[1]
    assert other["row_groups"] != build["row_groups"]


def test_parquet_tokenizer_val_and_train_are_disjoint_row_groups(corpus, group_reads):
    tok_dir, build, _target = _build_tokenizer(corpus, "tok")
    tok_groups = {tuple(g) for g in build["row_groups"]}
    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    group_reads.clear()

    out = corpus["tmp"] / "shards"
    manifest = prepare_shards(
        out_dir=out, tokenizer_dir=tok_dir, dataset="synthetic/unit-test", config="v1", data_files=corpus["dir"],
        val_tokens=2500, train_tokens=9000,
    )
    split = manifest["row_group_split"]
    val_groups = {tuple(g) for g in split["val"]}
    assert {tuple(g) for g in split["tokenizer"]} == tok_groups, "prep must exclude exactly the tokenizer's row groups"
    assert {tuple(g) for g in split["excluded_from_train"]} == tok_groups | val_groups
    assert split["disjoint"] is True and not (tok_groups & val_groups)
    assert manifest["tokenizer_sample"]["disjoint_from_val_and_train"] is True

    # Validation: whole row groups, sized by val_tokens, taken at the same stride (not one block).
    val_marks = _marker_list(tok, out / "val.bin")
    assert set(val_marks) == _docs_of(val_groups) and len(val_marks) == len(val_groups) * GROUP_ROWS
    assert manifest["token_counts"]["val"] >= 2500
    assert manifest["token_counts"]["val"] * (len(val_groups) - 1) / len(val_groups) < 2500, "one row group too many"
    assert len(val_groups) >= 3 and len({f for f, _g in val_groups}) >= 2, f"validation is not spread: {sorted(val_groups)}"
    assert _max_cyclic_gap(val_groups) < N_GROUPS - 2 * len(val_groups), f"validation row groups are adjacent: {sorted(val_groups)}"

    # Training: every other row, in file order, and the excluded groups were never even read for it.
    train_marks = _marker_list(tok, out / "train.bin")
    expected = [d for d in range(N_DOCS) if _group_of(d) not in tok_groups | val_groups]
    assert train_marks == expected[: len(train_marks)] and len(train_marks) > 100
    tok_docs, val_docs, train_docs = _docs_of(tok_groups), set(val_marks), set(train_marks)
    assert not (tok_docs & val_docs) and not (tok_docs & train_docs) and not (val_docs & train_docs)
    assert not (set(group_reads) & tok_groups), "prep read a tokenizer row group"
    assert manifest["doc_ranges"]["train"] == [0, len(train_marks)]
    verify_manifest(out, tokenizer_dir=tok_dir)

    # A manifest whose lists overlap is refused.
    tampered = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    tampered["row_group_split"]["val"].append(tampered["row_group_split"]["tokenizer"][0])
    (out / "manifest.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)row group"):
        verify_manifest(out, tokenizer_dir=tok_dir)

    # Deterministic: the same inputs give the same split and the same bytes.
    again = prepare_shards(
        out_dir=corpus["tmp"] / "shards2", tokenizer_dir=tok_dir, dataset="synthetic/unit-test", config="v1",
        data_files=corpus["dir"], val_tokens=2500, train_tokens=9000,
    )
    assert again["row_group_split"] == split
    assert again["shards"]["val"]["sha256"] == manifest["shards"]["val"]["sha256"]
    assert again["shards"]["train"]["sha256"] == manifest["shards"]["train"]["sha256"]

    # Document counts do not size a row-group validation set.
    with pytest.raises(ValueError, match="val_tokens"):
        prepare_shards(
            out_dir=corpus["tmp"] / "bad", tokenizer_dir=tok_dir, data_files=corpus["dir"], val_docs=30, train_tokens=9000
        )


def test_parquet_iteration_skips_excluded_row_groups_exactly(corpus):
    files = data_pipeline.resolve_data_files(corpus["dir"])
    groups = data_pipeline.list_parquet_row_groups(files)
    assert len(groups) == N_GROUPS and groups[0] == (0, 0, GROUP_ROWS) and groups[-1] == (N_FILES - 1, GROUPS_PER_FILE - 1, GROUP_ROWS)
    excluded = {(0, 0), (0, 1), (1, 7), (3, 14)}
    kept = [d for d in range(N_DOCS) if _group_of(d) not in excluded]
    read_log: list[tuple[int, int]] = []
    rows = [r["text"] for r in data_pipeline.iter_parquet_documents(files, exclude_row_groups=excluded, read_log=read_log)]
    assert [int(t[3:8]) for t in rows] == kept
    assert not (set(read_log) & excluded) and len(read_log) == N_GROUPS - len(excluded)
    for skip in (0, 1, 9, 10, 11, 135, 140, 141, len(kept) - 1, len(kept), len(kept) + 5):
        got = [int(r["text"][3:8]) for r in data_pipeline.iter_parquet_documents(files, skip_rows=skip, exclude_row_groups=excluded)]
        assert got == kept[skip:], f"skip_rows={skip}"

    order, info = data_pipeline.row_group_stride_order(groups, seed=1337)
    assert sorted(order) == [(f, g) for f, g, _n in groups], "the stride order must visit every row group once"
    assert order == data_pipeline.row_group_stride_order(groups, seed=1337)[0]
    assert math.gcd(info["step"], N_GROUPS) == 1 and info["num_row_groups"] == N_GROUPS
    for n in (4, 12, 30):
        assert _max_cyclic_gap(order[:n]) <= 2 * math.ceil(N_GROUPS / n), f"first {n} groups of the order are bunched"
    picked = [[int(r["text"][3:8]) for r in data_pipeline.iter_parquet_row_groups(files, [g])] for g in order[:3]]
    assert [set(p) for p in picked] == [_docs_of([g]) for g in order[:3]]


def test_parquet_prep_resume_matches_single_pass(corpus):
    tok_dir, _build, _target = _build_tokenizer(corpus, "tok")
    common = dict(
        tokenizer_dir=tok_dir, dataset="synthetic/unit-test", config="v1", data_files=corpus["dir"], val_tokens=2500,
        shard_tokens=3000, shuffle_seed=5,
    )
    single = prepare_shards(out_dir=corpus["tmp"] / "single", train_tokens=12000, **common)
    part = prepare_shards(out_dir=corpus["tmp"] / "two", train_tokens=6000, **common)
    grown = prepare_shards(out_dir=corpus["tmp"] / "two", train_tokens=12000, resume=True, **common)
    assert part["row_group_split"] == single["row_group_split"] == grown["row_group_split"]
    assert [s["sha256"] for s in grown["shards"]["train_shards"]] == [s["sha256"] for s in single["shards"]["train_shards"]]
    assert grown["shards"]["val"]["sha256"] == single["shards"]["val"]["sha256"]
    assert grown["doc_ranges"] == single["doc_ranges"] and grown["complete"] is True
    verify_manifest(corpus["tmp"] / "two", tokenizer_dir=tok_dir)
    with pytest.raises(ValueError, match="(?i)row.group split|different settings"):
        prepare_shards(out_dir=corpus["tmp"] / "two", train_tokens=12000, resume=True, **{**common, "val_tokens": 5000})


def test_parquet_prep_with_head_range_or_unknown_tokenizer(corpus):
    """A tokenizer built from the head of the same files (older builds) excludes the row groups it covers."""
    docs = corpus["docs"]
    files = data_pipeline.resolve_data_files(corpus["dir"])
    head_dir = corpus["tmp"] / "head_tok"
    train_lm.build_or_load_tokenizer(head_dir, "synthetic/unit-test", "v1", vocab_size=600, sample_bytes=3000, dataset_iter=docs)
    record_path = head_dir / "tokenizer_build.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record.update(docs_consumed=25, data_files=data_pipeline.describe_data_files(files))
    record_path.write_text(json.dumps(record), encoding="utf-8")

    manifest = prepare_shards(
        out_dir=corpus["tmp"] / "head", tokenizer_dir=head_dir, dataset="synthetic/unit-test", config="v1",
        data_files=corpus["dir"], val_tokens=1200, train_tokens=3000,
    )
    split = manifest["row_group_split"]
    assert split["tokenizer"] == [[0, 0], [0, 1], [0, 2]], "rows [0, 25) lie in the first three row groups"
    assert manifest["tokenizer_sample"]["disjoint_from_val_and_train"] is True
    tok = PreTrainedTokenizerFast.from_pretrained(head_dir)
    assert not (set(_marker_list(tok, corpus["tmp"] / "head" / "train.bin")) | set(_marker_list(tok, corpus["tmp"] / "head" / "val.bin"))) & set(range(30))

    # No build record: the claim cannot be made, and the caller has to say what to skip.
    legacy_dir = _legacy_tokenizer_dir(corpus["tmp"], docs)
    with pytest.raises(ValueError, match="skip-tokenizer-docs"):
        prepare_shards(out_dir=corpus["tmp"] / "noinfo", tokenizer_dir=legacy_dir, data_files=corpus["dir"], val_tokens=1200, train_tokens=3000)
    unknown = prepare_shards(
        out_dir=corpus["tmp"] / "unknown", tokenizer_dir=legacy_dir, data_files=corpus["dir"], skip_tokenizer_docs=0,
        val_tokens=1200, train_tokens=3000,
    )
    assert unknown["row_group_split"]["tokenizer"] == [] and unknown["tokenizer_sample"]["disjoint_from_val_and_train"] is None


def test_row_group_cli_options():
    args = data_pipeline._build_arg_parser().parse_args(["--data-files", "x", "--val-tokens", "5000", "--split-seed", "3"])
    assert (args.val_tokens, args.split_seed, args.val_docs) == (5000, 3, None)
    defaults = data_pipeline._build_arg_parser().parse_args([])
    assert defaults.val_tokens is None and defaults.split_seed is None and defaults.val_docs is None


def test_row_group_stride_order_small_and_empty_edge_cases():
    """row_group_stride_order must be a deterministic coprime bijection for G=0,1,2,3..100 and ignore 0-row groups."""
    for g_count in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 100):
        groups = [(g // 5, g % 5, 10) for g in range(g_count)]
        order, info = data_pipeline.row_group_stride_order(groups, seed=1337)
        assert info["num_row_groups"] == g_count
        assert len(order) == g_count and len(set(order)) == g_count
        assert set(order) == {(g // 5, g % 5) for g in range(g_count)}
        if g_count > 0:
            assert math.gcd(info["step"], g_count) == 1
            assert 0 <= info["start"] < g_count
        assert order == data_pipeline.row_group_stride_order(groups, seed=1337)[0]

    mixed = [(0, 0, 0), (0, 1, 10), (0, 2, 0), (1, 0, 5)]
    order, info = data_pipeline.row_group_stride_order(mixed, seed=1337)
    assert info["num_row_groups"] == 2 and set(order) == {(0, 1), (1, 0)}


def test_parquet_val_tokens_exhaustion_leaves_no_orphan_val_bin(corpus):
    """When val_tokens exceeds all available row groups, prep fails cleanly with no orphan val.bin or .tmp files."""
    tok_dir, _build, _target = _build_tokenizer(corpus, "tok_val_exhaust")
    out = corpus["tmp"] / "val_exhaust"
    with pytest.raises(ValueError, match="val_tokens"):
        prepare_shards(
            out_dir=out,
            tokenizer_dir=tok_dir,
            dataset="synthetic/unit-test",
            config="v1",
            data_files=corpus["dir"],
            val_tokens=10_000_000,
            train_tokens=1000,
            shard_tokens=500,
        )
    assert list(out.iterdir()) == [], f"Expected empty output dir on val exhaustion, found {list(out.iterdir())}"


def test_parquet_verify_manifest_and_resume_reject_tampered_row_group_split(corpus):
    """verify_manifest and resume=True must reject disjoint=False, duplicate excluded_from_train, and tampered split metadata."""
    tok_dir, _build, _target = _build_tokenizer(corpus, "tok_tamper")
    common = dict(
        tokenizer_dir=tok_dir,
        dataset="synthetic/unit-test",
        config="v1",
        data_files=corpus["dir"],
        val_tokens=2500,
        shard_tokens=3000,
        shuffle_seed=5,
    )
    out = corpus["tmp"] / "tamper_shards"
    prepare_shards(out_dir=out, train_tokens=6000, **common)
    mpath = out / "manifest.json"
    orig = json.loads(mpath.read_text(encoding="utf-8"))

    # 1. disjoint=False refused by verify_manifest
    m1 = json.loads(json.dumps(orig))
    m1["row_group_split"]["disjoint"] = False
    mpath.write_text(json.dumps(m1), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)row group"):
        verify_manifest(out, tokenizer_dir=tok_dir)

    # 2. duplicate entry in excluded_from_train refused by verify_manifest
    m2 = json.loads(json.dumps(orig))
    m2["row_group_split"]["excluded_from_train"].append(m2["row_group_split"]["excluded_from_train"][0])
    mpath.write_text(json.dumps(m2), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)row group"):
        verify_manifest(out, tokenizer_dir=tok_dir)

    # 3. changed stride step in saved manifest refused by resume=True
    m3 = json.loads(json.dumps(orig))
    m3["row_group_split"]["step"] += 1
    mpath.write_text(json.dumps(m3), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)row-group split"):
        prepare_shards(out_dir=out, train_tokens=9000, resume=True, **common)

    # 4. tampered val row group overlapping tokenizer refused upfront by resume=True
    m4 = json.loads(json.dumps(orig))
    m4["row_group_split"]["val"].append(m4["row_group_split"]["tokenizer"][0])
    mpath.write_text(json.dumps(m4), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)overlap|invalid"):
        prepare_shards(out_dir=out, train_tokens=9000, resume=True, **common)
