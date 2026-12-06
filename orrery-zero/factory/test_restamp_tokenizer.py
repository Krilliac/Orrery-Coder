"""Offline tests for restamp_tokenizer (C5-T0, C5-T2, C5-RA): tiny fixture tokenizer and shards in tmp dirs, CPU only."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_multilang_shards as bms  # noqa: E402
import restamp_tokenizer as R  # noqa: E402
from orrery import code_tokenizer as ct  # noqa: E402
from orrery import formats  # noqa: E402
from orrery.data_pipeline import compute_tokenizer_sidecars_sha256, verify_manifest  # noqa: E402

VOCAB = 512


def _corpus() -> list[str]:
    rows = []
    for i in range(300):
        rows.append(f"def func_{i % 17}(x, y):\r\n\treturn x + y * {i}  # é café\r\nWrite-Host 'value {i}'\n"
                    f"    if (x == {i}) {{ return None }}\n")
    return rows


def _docs(n: int = 40, offset: int = 0) -> list[tuple[str, str]]:
    return [(f"src/m{(i + offset) % 5}.ps1", f"Write-Host 'doc {i + offset}'\r\n\tif ($x) {{ {i} }}\n") for i in range(n)]


@pytest.fixture(scope="module")
def old_tok_template(tmp_path_factory) -> Path:
    """A BOS-post-processor tokenizer (what tok32k_ml_v2 is), with its tokenizer_manifest.json."""
    root = tmp_path_factory.mktemp("tok_template") / "tok_old"
    ct.train_code_tokenizer(root, _corpus(), vocab_size=VOCAB, pretokenizer="llama3")
    manifest = {"schema_version": 1, "tokenizer_name": "tok_old",
                "tokenizer_json_sha256": R.sha256_file(root / "tokenizer.json"), "vocab_size": VOCAB}
    (root / "tokenizer_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


@pytest.fixture()
def old_tok(old_tok_template, tmp_path) -> Path:
    dst = tmp_path / "tok_old"
    shutil.copytree(old_tok_template, dst)
    return dst


def _tree_digest(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): R.sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def _write_shards(root: Path, tok_dir: Path, *, extra_ids_in_train: list[int] | None = None, kind: str | None = None,
                  allowed: list[int] | None = None) -> Path:
    """Shards built the way the shard builder does: file_sep + literal body + eos, uint16 raw .bin."""
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir), local_files_only=True)
    sep = bms.file_sep_token_id(tok)
    root.mkdir(parents=True)

    def write(name: str, docs: list[tuple[str, str]], extra: list[int] | None = None) -> dict:
        arrays = bms.encode_documents(tok, docs, sep)
        flat = np.concatenate(arrays).astype("<u2")
        if extra:
            flat = np.concatenate([flat, np.asarray(extra, dtype="<u2")])
        path = root / name
        flat.tofile(path)
        return {"filename": name, "num_bytes": path.stat().st_size, "num_tokens": int(flat.size),
                "sha256": R.sha256_file(path)}

    val = write("gen-x-val.bin", _docs(10, 100))
    t0 = write("gen-x-train_000.bin", _docs(20), extra_ids_in_train)
    t1 = write("gen-x-train_001.bin", _docs(20, 20))
    t0.update(doc_range=[10, 30], nonempty_docs=20)
    t1.update(doc_range=[30, 50], nonempty_docs=20)
    manifest = {
        "complete": True, "dataset": "x", "format_version": 2, "dtype": "uint16", "vocab_size": VOCAB,
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, 10], "train": [10, 50]},
        "shards": {"val": val, "train_shards": [t0, t1]},
        "token_counts": {"val": val["num_tokens"], "train": t0["num_tokens"] + t1["num_tokens"]},
        "tokenizer_dir": "../" + tok_dir.name, "tokenizer_json_sha256": R.sha256_file(tok_dir / "tokenizer.json"),
    }
    if kind:
        manifest["kind"] = kind
    if allowed is not None:
        manifest["allowed_special_ids"] = allowed
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "heldout_x.jsonl").write_text('{"text": "a"}\n', encoding="utf-8")
    return root


def _restamp_tok(old_tok: Path, tmp_path: Path, name: str = "tok_v2r1") -> tuple[Path, dict]:
    new = tmp_path / name
    return new, R.restamp_tokenizer(old_tok, new, _docs(60))


# --------------------------------------------------------------------------------------------------------------
# tokenizer
# --------------------------------------------------------------------------------------------------------------
def test_restamp_tokenizer_drops_bos_keeps_ids_and_never_touches_source(old_tok, tmp_path):
    from transformers import PreTrainedTokenizerFast

    from orrery.train_lm import legacy_tokenizer_problems, tokenizer_adds_bos

    before = _tree_digest(old_tok)
    old = PreTrainedTokenizerFast.from_pretrained(str(old_tok), local_files_only=True)
    assert tokenizer_adds_bos(old)

    new_dir, info = _restamp_tok(old_tok, tmp_path)
    assert _tree_digest(old_tok) == before, "the source tokenizer directory must be untouched"
    assert info["ids_identical"] and info["vocab_merges_equal"] and info["sample_docs"] == 60
    assert info["old_tokenizer_json_sha256"] != info["new_tokenizer_json_sha256"]
    assert info["old_tokenizer_sidecars_sha256"] != info["new_tokenizer_sidecars_sha256"]  # resume refusal is expected

    new = PreTrainedTokenizerFast.from_pretrained(str(new_dir), local_files_only=True)
    assert json.loads((new_dir / "tokenizer.json").read_text(encoding="utf-8"))["post_processor"] is None
    assert not tokenizer_adds_bos(new)
    assert new.init_kwargs["document_format"] == R.DOCUMENT_FORMAT
    assert json.loads((new_dir / "tokenizer_config.json").read_text(encoding="utf-8"))["add_bos_token"] is False
    assert legacy_tokenizer_problems(new) == []
    assert info["new_tokenizer_sidecars_sha256"] == compute_tokenizer_sidecars_sha256(new_dir)
    manifest = json.loads((new_dir / "tokenizer_manifest.json").read_text(encoding="utf-8"))
    assert manifest["tokenizer_name"] == "tok_v2r1" and manifest["tokenizer_json_sha256"] == info["new_tokenizer_json_sha256"]


def test_check_tokenizer_passes_on_restamped_and_fails_on_bos_source(old_tok, tmp_path):
    import train_multilang_tokenizer as T
    from transformers import PreTrainedTokenizerFast

    eval_texts = {"powershell": {"texts": [c for _p, c in _docs(30)]}}
    new_dir, _ = _restamp_tok(old_tok, tmp_path)
    new = PreTrainedTokenizerFast.from_pretrained(str(new_dir), local_files_only=True)
    checks = T.check_tokenizer(new_dir, new, eval_texts, seed=1, round_trip_cases=20, pretokenizer="llama3")
    assert checks["bos_post_processor"] is False
    old = PreTrainedTokenizerFast.from_pretrained(str(old_tok), local_files_only=True)
    with pytest.raises(RuntimeError, match="automatic <bos>"):
        T.check_tokenizer(old_tok, old, eval_texts, seed=1, round_trip_cases=20, pretokenizer="llama3")


def test_changed_merge_is_refused(old_tok, tmp_path):
    new_dir, _ = _restamp_tok(old_tok, tmp_path)
    path = new_dir / "tokenizer.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    merges = data["model"]["merges"]
    merges[0], merges[1] = merges[1], merges[0]  # one changed merge order changes the segmentation
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(R.RestampError, match="vocab, merges"):
        R.verify_tokenizer_equivalent(old_tok, new_dir, _docs(60))


def test_encoding_difference_is_refused_even_when_sections_match(old_tok, tmp_path):
    """Equal vocab/merges but a BOS post-processor left in place is refused (the new tokenizer must add no token)."""
    new_dir, _ = _restamp_tok(old_tok, tmp_path)
    # put the BOS post-processor back: sections equal, but the new tokenizer adds <bos>
    path = new_dir / "tokenizer.json"
    old_data = json.loads((old_tok / "tokenizer.json").read_text(encoding="utf-8"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["post_processor"] = old_data["post_processor"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(R.RestampError, match="post_processor null"):
        R.verify_tokenizer_equivalent(old_tok, new_dir, _docs(10))


def test_restamp_refuses_existing_destination_same_dir_and_no_bos_source(old_tok, tmp_path):
    new_dir, _ = _restamp_tok(old_tok, tmp_path)
    with pytest.raises(R.RestampError, match="exists"):
        R.restamp_tokenizer(old_tok, new_dir, _docs(5))
    with pytest.raises(R.RestampError, match="nothing to restamp"):
        R.restamp_tokenizer(new_dir, tmp_path / "again", _docs(5))  # already BOS-less
    assert not (tmp_path / "again").exists()


def test_gguf_base_role_writes_add_bos_false_for_restamped(old_tok, tmp_path):
    from orrery.export_gguf import _load_tokenizer_payload

    new_dir, _ = _restamp_tok(old_tok, tmp_path)
    assert _load_tokenizer_payload(old_tok, vocab_size=VOCAB, cfg={}, role="base")["add_bos_token"] is True
    assert _load_tokenizer_payload(new_dir, vocab_size=VOCAB, cfg={}, role="base")["add_bos_token"] is False


# --------------------------------------------------------------------------------------------------------------
# shards
# --------------------------------------------------------------------------------------------------------------
def test_restamp_shard_dir_links_verifies_and_records(old_tok, tmp_path):
    new_tok, info = _restamp_tok(old_tok, tmp_path)
    src = _write_shards(tmp_path / "shards_v4", old_tok)
    src_before = _tree_digest(src)
    dst = tmp_path / "shards_v4r1"
    record = R.restamp_shard_dir(src, dst, old_tokenizer_dir=old_tok, new_tokenizer_dir=new_tok, tokenizer_info=info)
    assert _tree_digest(src) == src_before, "the source shard directory must be untouched"

    for name in ("gen-x-val.bin", "gen-x-train_000.bin", "gen-x-train_001.bin", "heldout_x.jsonl"):
        assert R.sha256_file(dst / name) == R.sha256_file(src / name)
    assert record["shard_files"]["hardlink"] + record["shard_files"]["copy"] == 4
    if record["shard_files"]["hardlink"]:
        assert os.path.samestat(os.stat(src / "gen-x-val.bin"), os.stat(dst / "gen-x-val.bin"))

    new_manifest = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    old_manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    assert new_manifest["tokenizer_dir"] == "../tok_v2r1"
    assert new_manifest["tokenizer_json_sha256"] == info["new_tokenizer_json_sha256"]
    changed = {k for k in new_manifest if new_manifest[k] != old_manifest.get(k)}
    assert changed == {"tokenizer_dir", "tokenizer_json_sha256"}
    verify_manifest(dst, tokenizer_dir=dst / new_manifest["tokenizer_dir"])

    loaded = R.load_restamp(dst)
    assert loaded["schema"] == "orrery-tokenizer-restamp-v1" and loaded["kind"] == "pretrain-shards"
    assert loaded["old_manifest_sha256"] == R.sha256_file(src / "manifest.json")
    assert loaded["new_manifest_sha256"] == R.sha256_file(dst / "manifest.json")
    assert loaded["train_sha256"] == [i["sha256"] for i in old_manifest["shards"]["train_shards"]]
    assert loaded["val_sha256"] == old_manifest["shards"]["val"]["sha256"]
    assert "start fresh" in loaded["resume_note"]
    hist = np.load(dst / "token_histogram.npy")
    assert hist.shape == (VOCAB,) and hist[1] == 0 and hist[2] > 0 and hist[15] > 0
    assert set(np.nonzero(hist[:40])[0].tolist()) == {2, 15}
    assert loaded["id_scan"]["low_id_counts"].keys() == {"2", "15"}


def test_scan_refuses_planted_id_16_and_writes_nothing(old_tok, tmp_path):
    new_tok, info = _restamp_tok(old_tok, tmp_path)
    src = _write_shards(tmp_path / "bad", old_tok, extra_ids_in_train=[16])
    dst = tmp_path / "bad_r1"
    with pytest.raises(R.RestampError, match=r"outside the allowed set \[2, 15\].*16"):
        R.restamp_shard_dir(src, dst, old_tokenizer_dir=old_tok, new_tokenizer_dir=new_tok, tokenizer_info=info)
    assert not dst.exists()


def test_scan_refuses_bos_id_and_out_of_vocab_id(old_tok, tmp_path):
    new_tok, info = _restamp_tok(old_tok, tmp_path)
    for name, extra, message in (("bos", [1], r"outside the allowed"), ("oov", [VOCAB + 3], "vocab size")):
        src = _write_shards(tmp_path / name, old_tok, extra_ids_in_train=extra)
        with pytest.raises(R.RestampError, match=message):
            R.restamp_shard_dir(src, tmp_path / (name + "_r1"), old_tokenizer_dir=old_tok, new_tokenizer_dir=new_tok,
                                tokenizer_info=info)


def test_midtrain_set_is_scanned_against_its_declared_ids(old_tok, tmp_path):
    new_tok, info = _restamp_tok(old_tok, tmp_path)
    ok = _write_shards(tmp_path / "mid", old_tok, extra_ids_in_train=[4, 16, 17, 5], kind="midtrain-structured",
                       allowed=[2, 4, 5, 15, 16, 17])
    record = R.restamp_shard_dir(ok, tmp_path / "mid_r1", old_tokenizer_dir=old_tok, new_tokenizer_dir=new_tok, tokenizer_info=info)
    assert record["kind"] == "midtrain-structured" and record["id_scan"]["low_id_counts"]["16"] == 1
    undeclared = _write_shards(tmp_path / "mid2", old_tok, extra_ids_in_train=[4], kind="midtrain-structured")
    with pytest.raises(R.RestampError, match="allowed_special_ids"):
        R.restamp_shard_dir(undeclared, tmp_path / "mid2_r1", old_tokenizer_dir=old_tok, new_tokenizer_dir=new_tok, tokenizer_info=info)
    narrow = _write_shards(tmp_path / "mid3", old_tok, extra_ids_in_train=[4, 19], kind="midtrain-structured", allowed=[2, 4, 15])
    with pytest.raises(R.RestampError, match="outside the allowed"):
        R.restamp_shard_dir(narrow, tmp_path / "mid3_r1", old_tokenizer_dir=old_tok, new_tokenizer_dir=new_tok, tokenizer_info=info)


def test_manifest_with_other_tokenizer_or_bad_shard_sha_is_refused(old_tok, tmp_path):
    new_tok, info = _restamp_tok(old_tok, tmp_path)
    src = _write_shards(tmp_path / "s", old_tok)
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    manifest["tokenizer_json_sha256"] = "0" * 64
    (src / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(R.RestampError, match="not built with the source tokenizer"):
        R.restamp_shard_dir(src, tmp_path / "s_r1", old_tokenizer_dir=old_tok, new_tokenizer_dir=new_tok, tokenizer_info=info)
    manifest["tokenizer_json_sha256"] = R.sha256_file(old_tok / "tokenizer.json")
    manifest["shards"]["val"]["sha256"] = "1" * 64
    (src / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(R.RestampError, match="sha256 does not match"):
        R.restamp_shard_dir(src, tmp_path / "s_r1", old_tokenizer_dir=old_tok, new_tokenizer_dir=new_tok, tokenizer_info=info)
    assert not (tmp_path / "s_r1").exists()


def test_manifest_sha_check_refuses_a_shard_missing_one_byte(old_tok, tmp_path):
    new_tok, info = _restamp_tok(old_tok, tmp_path)
    src = _write_shards(tmp_path / "s", old_tok)
    dst = tmp_path / "s_r1"
    R.restamp_shard_dir(src, dst, old_tokenizer_dir=old_tok, new_tokenizer_dir=new_tok, tokenizer_info=info)
    victim = dst / "gen-x-train_000.bin"
    data = victim.read_bytes()
    victim.unlink()  # break the hardlink first so the source shard is never edited
    victim.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="byte size mismatch"):
        verify_manifest(dst, tokenizer_dir=new_tok)
    victim.write_bytes(bytes([data[0] ^ 1]) + data[1:])  # same size, one flipped bit
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest(dst, tokenizer_dir=new_tok)
    assert R.sha256_file(src / "gen-x-train_000.bin") == json.loads((src / "manifest.json").read_text())["shards"]["train_shards"][0]["sha256"]


def test_shard_restamp_refuses_existing_destination(old_tok, tmp_path):
    new_tok, info = _restamp_tok(old_tok, tmp_path)
    src = _write_shards(tmp_path / "s", old_tok)
    (tmp_path / "taken").mkdir()
    with pytest.raises(R.RestampError, match="exists"):
        R.restamp_shard_dir(src, tmp_path / "taken", old_tokenizer_dir=old_tok, new_tokenizer_dir=new_tok, tokenizer_info=info)


def test_cross_volume_copy_fallback_is_hash_checked(old_tok, tmp_path, monkeypatch):
    new_tok, info = _restamp_tok(old_tok, tmp_path)
    src = _write_shards(tmp_path / "s", old_tok)

    def no_link(*_a, **_k):
        raise OSError("cross-device link")

    monkeypatch.setattr(R.os, "link", no_link)
    record = R.restamp_shard_dir(src, tmp_path / "s_r1", old_tokenizer_dir=old_tok, new_tokenizer_dir=new_tok, tokenizer_info=info)
    assert record["shard_files"] == {"hardlink": 0, "copy": 4}


# --------------------------------------------------------------------------------------------------------------
# C5-RA alias reader
# --------------------------------------------------------------------------------------------------------------
def test_restamp_alias_pairs_recorded_shas_only(old_tok, tmp_path):
    new_tok, info = _restamp_tok(old_tok, tmp_path)
    src = _write_shards(tmp_path / "s", old_tok)
    dst = tmp_path / "s_r1"
    record = R.restamp_shard_dir(src, dst, old_tokenizer_dir=old_tok, new_tokenizer_dir=new_tok, tokenizer_info=info)
    rec = R.load_restamp(dst / "restamp.json")

    def data(manifest: str, tok: str) -> dict:
        return {"manifest_sha256": manifest, "tokenizer_json_sha256": tok,
                "train_sha256": list(record["train_sha256"]), "val_sha256": record["val_sha256"]}

    a = data(record["old_manifest_sha256"], record["old_tokenizer_json_sha256"])
    b = data(record["new_manifest_sha256"], record["new_tokenizer_json_sha256"])
    assert R.restamp_alias(rec, a, b) and R.restamp_alias(rec, b, a)
    assert not R.restamp_alias(rec, a, dict(a)), "equal fingerprints need no alias"
    assert not R.restamp_alias(rec, a, data(record["new_manifest_sha256"], "f" * 64)), "unrecorded tokenizer sha"
    assert not R.restamp_alias(rec, a, data("e" * 64, record["new_tokenizer_json_sha256"])), "unrecorded manifest sha"
    assert not R.restamp_alias(rec, a, {**b, "val_sha256": "d" * 64})
    assert not R.restamp_alias(rec, a, {**b, "train_sha256": record["train_sha256"][:1]})


def test_load_restamp_rejects_wrong_schema_and_non_identity_records(tmp_path):
    bad = tmp_path / "restamp.json"
    bad.write_text(json.dumps({"schema": "other"}), encoding="utf-8")
    with pytest.raises(R.RestampError, match="not a orrery-tokenizer-restamp-v1"):
        R.load_restamp(bad)
    bad.write_text(json.dumps({"schema": R.SCHEMA}), encoding="utf-8")
    with pytest.raises(R.RestampError, match="missing"):
        R.load_restamp(tmp_path)
    full = {"schema": R.SCHEMA, **{k: "x" for k in R._REQUIRED_KEYS}, "vocab_merges_equal": True, "ids_identical": False,
            "train_sha256_unchanged": True, "val_sha256_unchanged": True}
    bad.write_text(json.dumps(full), encoding="utf-8")
    with pytest.raises(R.RestampError, match="identity-preserving"):
        R.load_restamp(bad)


# --------------------------------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------------------------------
def test_cli_restamps_tokenizer_and_two_shard_dirs(old_tok, tmp_path):
    a = _write_shards(tmp_path / "a", old_tok)
    b = _write_shards(tmp_path / "b", old_tok)
    new = tmp_path / "tok_new"
    rc = R.main(["--old-tokenizer-dir", str(old_tok), "--new-tokenizer-dir", str(new), "--sample-docs", "50",
                 "--shard-dir", f"{a}={tmp_path / 'a_r1'}", "--shard-dir", f"{b}={tmp_path / 'b_r1'}"])
    assert rc == 0
    assert (new / "tokenizer.json").is_file()
    for name in ("a_r1", "b_r1"):
        assert R.load_restamp(tmp_path / name)["new_tokenizer_dir"] == "tok_new"


def test_cli_failure_leaves_no_new_directories(old_tok, tmp_path):
    good = _write_shards(tmp_path / "good", old_tok)
    bad = _write_shards(tmp_path / "bad", old_tok, extra_ids_in_train=[16])
    new = tmp_path / "tok_new"
    with pytest.raises(R.RestampError):
        R.main(["--old-tokenizer-dir", str(old_tok), "--new-tokenizer-dir", str(new), "--sample-docs", "20",
                "--shard-dir", f"{good}={tmp_path / 'good_r1'}", "--shard-dir", f"{bad}={tmp_path / 'bad_r1'}"])
    assert not new.exists() and not (tmp_path / "good_r1").exists() and not (tmp_path / "bad_r1").exists()
    assert (good / "manifest.json").is_file()


def test_cli_records_synthetic_sample_source_by_default(old_tok, tmp_path):
    a = _write_shards(tmp_path / "a", old_tok)
    rc = R.main(["--old-tokenizer-dir", str(old_tok), "--new-tokenizer-dir", str(tmp_path / "tok_new"),
                 "--sample-docs", "20", "--shard-dir", f"{a}={tmp_path / 'a_r1'}"])
    assert rc == 0
    source = R.load_restamp(tmp_path / "a_r1")["sample_source"]
    assert source["kind"] == "synthetic" and source["files"] == [] and source["file_count"] == 0
    assert source["synthetic_docs"] == 20 and source["jsonl_docs"] == 0


def test_cli_docs_jsonl_glob_records_split_sample_source(old_tok, tmp_path):
    held = tmp_path / "split" / "gen-1" / "heldout"
    held.mkdir(parents=True)
    for name in ("batch", "sql"):
        rows = [json.dumps({"text": f"echo {name} {i}\n"}) for i in range(5)]
        (held / f"{name}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    a = _write_shards(tmp_path / "a", old_tok)
    rc = R.main(["--old-tokenizer-dir", str(old_tok), "--new-tokenizer-dir", str(tmp_path / "tok_new"),
                 "--sample-docs", "12", "--docs-jsonl", str(held / "*.jsonl"),
                 "--shard-dir", f"{a}={tmp_path / 'a_r1'}"])
    assert rc == 0
    source = R.load_restamp(tmp_path / "a_r1")["sample_source"]
    assert source["kind"] == "split" and source["files"] == ["batch.jsonl", "sql.jsonl"] and source["file_count"] == 2
    assert source["jsonl_docs"] == 10 and source["synthetic_docs"] == 2


def test_docs_jsonl_glob_matching_nothing_is_an_error(tmp_path):
    with pytest.raises(R.RestampError, match="matched no files"):
        R.expand_docs_jsonl([tmp_path / "none" / "*.jsonl"])
