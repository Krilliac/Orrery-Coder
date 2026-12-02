"""Finalizing a prep that ended because its source ran out (``--finalize-exhausted``).

A manifest left ``"complete": false`` by an exhausted source otherwise needs ``--allow-incomplete-data`` on
every training run, and a check that is always overridden stops checking. Finalizing must only happen when
exhaustion is proven (every non-excluded source row is in the shards) and every shard still matches its hash.
CPU-only, synthetic parquet.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.data_pipeline as data_pipeline  # noqa: E402
from orrery.data_pipeline import (  # noqa: E402
    PinnedShardLoader,
    finalize_exhausted_prep,
    prepare_shards,
    verify_manifest,
)
from orrery.tests.test_review_fixes import _write_parquet_corpus  # noqa: E402
from orrery.tests.test_row_group_split import GROUP_ROWS, N_DOCS, N_FILES, _build_tokenizer  # noqa: E402
from orrery.tests.test_training_fixes import _prose_docs  # noqa: E402

COMMON = dict(dataset="synthetic/unit-test", config="v1", val_tokens=2500, shard_tokens=3000, shuffle_seed=5)


@pytest.fixture()
def corpus(tmp_path):
    docs = _prose_docs(N_DOCS)
    directory = tmp_path / "corpus"
    _write_parquet_corpus(directory, docs, n_files=N_FILES, row_group_size=GROUP_ROWS)
    return {"dir": directory, "docs": docs, "tmp": tmp_path}


def _exhausted_prep(corpus, name="exhausted"):
    """A prep that asks for far more tokens than the source holds: raises, leaves complete=false on disk."""
    tok_dir, _build, _target = _build_tokenizer(corpus, f"tok_{name}")
    out = corpus["tmp"] / name
    with pytest.raises(ValueError, match="Dataset exhausted after"):
        prepare_shards(
            out_dir=out, tokenizer_dir=tok_dir, data_files=corpus["dir"], train_tokens=10_000_000, **COMMON
        )
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] is False and manifest["target_train_tokens"] == 10_000_000
    assert len(manifest["shards"]["train_shards"]) >= 2
    return out, tok_dir, manifest


def _rewrite(out: Path, edit) -> None:
    path = out / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    edit(manifest)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def test_finalize_exhausted_prep_makes_manifest_strictly_valid(corpus):
    out, tok_dir, before = _exhausted_prep(corpus)
    with pytest.raises(ValueError, match="incomplete"):
        verify_manifest(out, tokenizer_dir=tok_dir)
    old_bytes = (out / "manifest.json").read_bytes()
    lines: list[str] = []

    finalized = finalize_exhausted_prep(out, corpus["dir"], progress=lines.append)

    actual = before["token_counts"]["train"]
    assert finalized["complete"] is True and finalized["target_train_tokens"] == actual
    record = finalized["finalized"]
    assert record["reason"] == "source_exhausted" and record["original_target"] == 10_000_000
    assert record["finalized_utc"]
    assert any("hashing val.bin" in line for line in lines) and any("hashing train_000.bin" in line for line in lines)

    on_disk = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == finalized
    assert (out / "manifest.pre-finalize.json").read_bytes() == old_bytes
    assert not list(out.glob("*.tmp"))
    # Everything but the three finalized fields is untouched.
    unchanged = {k: v for k, v in on_disk.items() if k not in ("complete", "target_train_tokens", "finalized")}
    assert unchanged == {k: v for k, v in before.items() if k not in ("complete", "target_train_tokens")}

    strict = verify_manifest(out, tokenizer_dir=tok_dir)  # no allow_incomplete
    assert strict["token_counts"]["train"] == actual

    # Training's unread-token budget comes from the shard files, which are the real count.
    loader = PinnedShardLoader(
        [out / s["filename"] for s in strict["shards"]["train_shards"]], seq_len=8, batch_size=1, pin_memory=False
    )
    try:
        assert loader.shard_len == actual
    finally:
        loader.close()


def test_finalize_is_idempotent_and_cli_works(corpus, capsys):
    out, _tok_dir, _before = _exhausted_prep(corpus)
    rc = data_pipeline.main(["--finalize-exhausted", "--out-dir", str(out), "--data-files", str(corpus["dir"])])
    assert rc == 0
    first = (out / "manifest.json").read_bytes()
    backup = (out / "manifest.pre-finalize.json").read_bytes()

    lines: list[str] = []
    again = finalize_exhausted_prep(out, corpus["dir"], progress=lines.append)
    assert again["complete"] is True
    assert (out / "manifest.json").read_bytes() == first
    assert (out / "manifest.pre-finalize.json").read_bytes() == backup
    assert len(lines) == 1 and "already finalized" in lines[0]
    assert json.loads(backup)["complete"] is False


def test_finalize_refuses_interrupted_prep(corpus):
    """Rows missing: a prep that reached a (smaller) target and was then marked incomplete is not exhausted."""
    tok_dir, _build, _target = _build_tokenizer(corpus, "tok_interrupted")
    out = corpus["tmp"] / "interrupted"
    prepare_shards(out_dir=out, tokenizer_dir=tok_dir, data_files=corpus["dir"], train_tokens=6000, **COMMON)
    _rewrite(out, lambda m: m.update(complete=False, target_train_tokens=10_000_000))
    before = (out / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="Not exhausted"):
        finalize_exhausted_prep(out, corpus["dir"], progress=None)
    assert (out / "manifest.json").read_bytes() == before
    assert not (out / "manifest.pre-finalize.json").exists()


def test_finalize_refuses_wrong_or_missing_source(corpus):
    out, _tok_dir, _before = _exhausted_prep(corpus)
    with pytest.raises(ValueError, match="--data-files is required"):
        finalize_exhausted_prep(out, None, progress=None)
    other = corpus["tmp"] / "other_corpus"
    _write_parquet_corpus(other, _prose_docs(N_DOCS - 40), n_files=N_FILES, row_group_size=GROUP_ROWS)
    with pytest.raises(ValueError, match="not the files this prep was made from"):
        finalize_exhausted_prep(out, other, progress=None)
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["complete"] is False


def test_finalize_refuses_tampered_shard_hash(corpus):
    out, _tok_dir, _before = _exhausted_prep(corpus)
    shard = out / "train_001.bin"
    raw = bytearray(shard.read_bytes())
    raw[10] ^= 0x01
    shard.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        finalize_exhausted_prep(out, corpus["dir"], progress=None)
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["complete"] is False
    assert not (out / "manifest.pre-finalize.json").exists()


def test_finalize_refuses_tampered_val_hash(corpus):
    out, _tok_dir, _before = _exhausted_prep(corpus)
    val = out / "val.bin"
    raw = bytearray(val.read_bytes())
    raw[0] ^= 0x01
    val.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        finalize_exhausted_prep(out, corpus["dir"], progress=None)


def test_finalize_refuses_size_mismatch_and_missing_shard(corpus):
    out, _tok_dir, _before = _exhausted_prep(corpus)
    with (out / "train_000.bin").open("ab") as f:
        f.write(b"\x00\x00")
    with pytest.raises(ValueError, match="byte size mismatch"):
        finalize_exhausted_prep(out, corpus["dir"], progress=None)
    (out / "train_000.bin").unlink()
    with pytest.raises(FileNotFoundError, match="Shard file missing"):
        finalize_exhausted_prep(out, corpus["dir"], progress=None)


def test_finalize_refuses_already_complete_non_exhausted_manifest(corpus):
    tok_dir, _build, _target = _build_tokenizer(corpus, "tok_complete")
    out = corpus["tmp"] / "complete"
    prepare_shards(out_dir=out, tokenizer_dir=tok_dir, data_files=corpus["dir"], train_tokens=6000, **COMMON)
    with pytest.raises(ValueError, match="nothing to finalize"):
        finalize_exhausted_prep(out, corpus["dir"], progress=None)


def test_finalize_refuses_target_not_above_written(corpus):
    out, _tok_dir, before = _exhausted_prep(corpus)
    _rewrite(out, lambda m: m.update(target_train_tokens=before["token_counts"]["train"]))
    with pytest.raises(ValueError, match="did not end short"):
        finalize_exhausted_prep(out, corpus["dir"], progress=None)


def _as_hub_manifest(m: dict, *, marker: bool) -> None:
    """Turn the local-parquet manifest into the Hub-stream shape (document ranges, no row groups)."""
    shift = 5
    for info in m["shards"]["train_shards"]:
        info["doc_range"] = [info["doc_range"][0] + shift, info["doc_range"][1] + shift]
    m["doc_ranges"] = {
        "tokenizer_skip": [0, 0],
        "val": [0, 1],
        "train": [shift, m["shards"]["train_shards"][-1]["doc_range"][1]],
    }
    m.pop("row_group_split")
    m["data_files"] = None
    if marker:
        m["source_exhausted"] = True


@pytest.mark.parametrize("marker", [False, True])
def test_finalize_refuses_hub_stream_manifests_even_with_a_marker(corpus, marker):
    out, _tok_dir, _before = _exhausted_prep(corpus)
    _rewrite(out, lambda m: _as_hub_manifest(m, marker=marker))
    before = (out / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="(?i)only local-parquet preps can be finalized"):
        finalize_exhausted_prep(out, None, progress=None)
    assert (out / "manifest.json").read_bytes() == before and not (out / "manifest.pre-finalize.json").exists()


def _one_row_short(m: dict, *, shard_end: bool, train_range: bool, raw_docs: bool) -> None:
    last = m["shards"]["train_shards"][-1]
    if shard_end:
        last["doc_range"][1] -= 1
    if train_range:
        m["doc_ranges"]["train"][1] -= 1
    if raw_docs:
        last["raw_docs"] -= 1


@pytest.mark.parametrize(
    "flags",
    [
        dict(shard_end=True, train_range=True, raw_docs=True),  # a prep that stopped one row early
        dict(shard_end=False, train_range=False, raw_docs=True),  # row count off by one only
        dict(shard_end=True, train_range=True, raw_docs=False),  # coverage end off by one only
    ],
)
def test_finalize_refuses_a_prep_that_is_one_row_short(corpus, flags):
    out, _tok_dir, _before = _exhausted_prep(corpus)
    _rewrite(out, lambda m: _one_row_short(m, **flags))
    before = (out / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="Not exhausted"):
        finalize_exhausted_prep(out, corpus["dir"], progress=None)
    assert (out / "manifest.json").read_bytes() == before and not (out / "manifest.pre-finalize.json").exists()


def test_finalize_refuses_a_different_existing_backup_and_says_how_to_proceed(corpus):
    out, tok_dir, _before = _exhausted_prep(corpus)
    backup = out / "manifest.pre-finalize.json"
    backup.write_text('{"older": true}\n', encoding="utf-8")
    before = (out / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="differs from the current manifest") as exc:
        finalize_exhausted_prep(out, corpus["dir"], progress=None)
    assert "--resume" in str(exc.value) and "move or delete" in str(exc.value)
    assert (out / "manifest.json").read_bytes() == before and backup.read_text(encoding="utf-8") == '{"older": true}\n'
    assert not list(out.glob("*.tmp"))
    backup.unlink()
    assert finalize_exhausted_prep(out, corpus["dir"], progress=None)["complete"] is True
    verify_manifest(out, tokenizer_dir=tok_dir)


def test_finalize_survives_a_failure_replacing_the_manifest_and_reruns(corpus, monkeypatch):
    out, tok_dir, _before = _exhausted_prep(corpus)
    old_bytes = (out / "manifest.json").read_bytes()
    real_replace = data_pipeline.os.replace

    def failing_replace(src, dst):
        if Path(dst).name == "manifest.json":
            raise OSError("injected failure at os.replace of manifest.json")
        return real_replace(src, dst)

    monkeypatch.setattr(data_pipeline.os, "replace", failing_replace)
    with pytest.raises(OSError, match="injected"):
        finalize_exhausted_prep(out, corpus["dir"], progress=None)
    monkeypatch.undo()

    assert (out / "manifest.json").read_bytes() == old_bytes
    assert (out / "manifest.pre-finalize.json").read_bytes() == old_bytes
    assert not list(out.glob("*.tmp"))
    with pytest.raises(ValueError, match="incomplete"):
        verify_manifest(out, tokenizer_dir=tok_dir)

    done = finalize_exhausted_prep(out, corpus["dir"], progress=None)  # the identical backup is accepted
    assert done["complete"] is True
    assert (out / "manifest.pre-finalize.json").read_bytes() == old_bytes
    verify_manifest(out, tokenizer_dir=tok_dir)


def test_finalize_output_warns_that_saved_training_states_need_the_backup(corpus):
    out, _tok_dir, _before = _exhausted_prep(corpus)
    lines: list[str] = []
    finalize_exhausted_prep(out, corpus["dir"], progress=lines.append)
    text = "\n".join(lines)
    assert "manifest SHA-256" in text and "manifest.pre-finalize.json" in text and "resume" in text


def test_finalize_refuses_non_dict_data_file_entry(corpus):
    out, _tok_dir, _before = _exhausted_prep(corpus)
    _rewrite(out, lambda m: m["data_files"].__setitem__(0, "not-a-dict"))
    with pytest.raises(ValueError, match="data_files"):
        finalize_exhausted_prep(out, corpus["dir"], progress=None)


def test_finalize_cli_refuses_other_prep_flags(corpus):
    out, _tok_dir, _before = _exhausted_prep(corpus)
    for extra in (["--train-tokens", "5"], ["--resume"], ["--shard-tokens", "7"], ["--dataset", "x/y"]):
        with pytest.raises(SystemExit):
            data_pipeline.main(["--finalize-exhausted", "--out-dir", str(out), "--data-files", str(corpus["dir"]), *extra])
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["complete"] is False


def test_verify_manifest_rejects_inconsistent_finalized_record(corpus):
    out, tok_dir, _before = _exhausted_prep(corpus)
    finalize_exhausted_prep(out, corpus["dir"], progress=None)
    good = json.loads((out / "manifest.json").read_text(encoding="utf-8"))

    for edit in (
        lambda m: m.update(target_train_tokens=m["target_train_tokens"] + 1),
        lambda m: m["finalized"].update(reason="something_else"),
        lambda m: m.update(complete=False),
    ):
        bad = json.loads(json.dumps(good))
        edit(bad)
        (out / "manifest.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="(?i)finalized record|incomplete"):
            verify_manifest(out, tokenizer_dir=tok_dir, allow_incomplete=bad["complete"] is False)
    (out / "manifest.json").write_text(json.dumps(good), encoding="utf-8")
    verify_manifest(out, tokenizer_dir=tok_dir)
